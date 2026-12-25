"""Command-line tool suite for managing, inspecting, and debugging `.mokv` stores."""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .engine import BaseMoKVEngine, MockMoKVEngine, TransformersMoKVEngine
from .format import inspect_mokv_file, parse_quant_format
from .repl import add_repl_args, run_repl_from_args
from .server import add_serve_args, run_server_from_args
from .store import ShardedMoKVStore

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _http_json(
    method: str, url: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error: {exc.reason}") from exc


def _build_local_engine(args: argparse.Namespace) -> BaseMoKVEngine:
    quant = parse_quant_format(getattr(args, "quant", "int4"))
    if getattr(args, "mock", False) or not getattr(args, "model", ""):
        return MockMoKVEngine(
            store_dir=args.store,
            model_name=getattr(args, "model", "") or "mock-mokv-tiny",
            quant_format=quant,
        )
    return TransformersMoKVEngine(
        model_id_or_path=args.model,
        store_dir=args.store,
        quant_format=quant,
        device=getattr(args, "device", "auto"),
    )


def _discover_model_ids(store_dir: Path) -> list[str]:
    if not store_dir.exists():
        return []
    out = []
    for p in sorted(store_dir.iterdir()):
        if p.is_dir() and _HEX64_RE.fullmatch(p.name.lower()):
            out.append(p.name.lower())
    return out


def cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if target.is_file():
        info = inspect_mokv_file(target)
        meta_p = target.with_suffix(".meta.json")
        if meta_p.exists():
            info["metadata"] = json.loads(meta_p.read_text(encoding="utf-8"))
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    store_dir = Path(args.store)
    model_ids = [args.model_id] if args.model_id else _discover_model_ids(store_dir)
    for mid in model_ids:
        store = ShardedMoKVStore(store_dir, mid)
        try:
            p = store.mokv_path(args.target)
        except ValueError:
            continue
        if p.exists():
            print(json.dumps(store.inspect(args.target), ensure_ascii=False, indent=2))
            return 0
    print(f"Error: .mokv file or mem_id not found: {args.target}", file=sys.stderr)
    return 1


def cmd_remember(args: argparse.Namespace) -> int:
    items: list[tuple[str, str]] = []
    if args.text:
        items.append((args.source or "cli", args.text))
    for p_str in args.paths:
        p = Path(p_str)
        if p.is_file():
            items.append((str(p), p.read_text(encoding="utf-8", errors="replace")))
        elif p.is_dir():
            exts = {
                e.strip().lower()
                for e in args.ext.split(",")
                if e.strip()
            }
            for f in sorted(p.rglob("*")):
                if f.is_file() and (not exts or f.suffix.lower() in exts):
                    items.append(
                        (str(f), f.read_text(encoding="utf-8", errors="replace"))
                    )
        else:
            print(f"Warning: path not found, skipping: {p}", file=sys.stderr)

    if not items:
        print("Error: provide --text or at least one file/directory", file=sys.stderr)
        return 1

    if args.endpoint:
        url = args.endpoint.rstrip("/") + "/v1/mokv/remember"
        total_stored = 0
        for src, content in items:
            resp = _http_json(
                "POST",
                url,
                {
                    "text": content,
                    "namespace": args.namespace,
                    "source": src,
                    "tags": args.tags,
                },
            )
            n = len(resp.get("stored_ids", []))
            total_stored += n
            print(f"[remote] {src}: stored={n}, bytes={resp.get('total_bytes', 0)}")
        print(f"Done. Total experts stored: {total_stored}")
        return 0

    engine = _build_local_engine(args)
    total_stored = 0
    for src, content in items:
        res = engine.remember(
            content, namespace=args.namespace, source=src, tags=args.tags
        )
        total_stored += len(res.stored_ids)
        print(
            f"[local] {src}: stored={len(res.stored_ids)}, "
            f"bytes={res.total_bytes}, superseded={len(res.superseded)}"
        )
    print(f"Done. Total experts stored: {total_stored} (model_id={engine.model_identify})")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    if args.endpoint:
        url = args.endpoint.rstrip("/") + "/v1/mokv/list"
        if args.namespace:
            url += "?" + urllib.parse.urlencode({"namespace": args.namespace})
        resp = _http_json("GET", url)
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        return 0

    store_dir = Path(args.store)
    model_ids = [args.model_id] if args.model_id else _discover_model_ids(store_dir)
    if not model_ids:
        print(f"No .mokv namespaces found under {store_dir}")
        return 0

    for mid in model_ids:
        store = ShardedMoKVStore(store_dir, mid)
        ids = store.list_ids(namespace=args.namespace)
        print(f"Model namespace: {mid} ({len(ids)} experts)")
        for eid in ids:
            info = store.inspect(eid)
            meta = info.get("metadata", {})
            src = meta.get("source", "")
            preview = meta.get("text_preview", "").replace("\n", " ")[:72]
            print(
                f"  {eid}  quant={info['quant_format']:4s}  "
                f"seq={info['seq_len']:4d}  bytes={info['file_bytes']:7d}  "
                f"src={src}  {preview}"
            )
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    if args.endpoint:
        url = args.endpoint.rstrip("/") + "/v1/mokv/forget"
        resp = _http_json("POST", url, {"mem_id": args.mem_id})
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        return 0

    store_dir = Path(args.store)
    model_ids = [args.model_id] if args.model_id else _discover_model_ids(store_dir)
    deleted = False
    for mid in model_ids:
        store = ShardedMoKVStore(store_dir, mid)
        if store.remove(args.mem_id):
            print(f"Deleted {args.mem_id} from {mid}")
            deleted = True
    if not deleted:
        print(f"Not found: {args.mem_id}", file=sys.stderr)
        return 1
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    store_dir = Path(args.store)
    model_ids = [args.model_id] if args.model_id else _discover_model_ids(store_dir)
    if not model_ids:
        print(f"Error: no model namespaces found under {store_dir}", file=sys.stderr)
        return 1
    if len(model_ids) > 1 and not args.model_id:
        print(
            f"Warning: {len(model_ids)} model namespaces found; exporting {model_ids[0]} "
            "(pass --model-id to choose another)",
            file=sys.stderr,
        )
    mid = model_ids[0]
    store = ShardedMoKVStore(store_dir, mid)
    n = store.export_jsonl(args.output, namespace=args.namespace)
    print(f"Exported {n} records from {mid} -> {args.output}")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    records = list(ShardedMoKVStore.iter_export_jsonl(args.input))
    if not records:
        print("No records found in input JSONL.")
        return 0

    if args.endpoint:
        url = args.endpoint.rstrip("/") + "/v1/mokv/remember"
        count = 0
        for rec in records:
            text = rec.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            resp = _http_json(
                "POST",
                url,
                {
                    "text": text,
                    "namespace": args.namespace or rec.get("namespace", "default"),
                    "source": rec.get("source", "import"),
                    "tags": rec.get("tags", []),
                    "chunk": False,
                },
            )
            count += len(resp.get("stored_ids", []))
        print(f"Imported {count} experts to {args.endpoint}")
        return 0

    engine = _build_local_engine(args)
    count = 0
    for rec in records:
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        res = engine.remember(
            text,
            namespace=args.namespace or rec.get("namespace", "default"),
            source=rec.get("source", "import"),
            tags=rec.get("tags", []),
            chunk=False,
        )
        count += len(res.stored_ids)
    print(f"Imported {count} experts into model {engine.model_identify}")
    return 0


def cmd_route_debug(args: argparse.Namespace) -> int:
    if args.endpoint:
        url = args.endpoint.rstrip("/") + "/v1/mokv/route-debug"
        resp = _http_json(
            "POST", url, {"query": args.query, "namespace": args.namespace}
        )
        print(json.dumps(resp, ensure_ascii=False, indent=2))
        return 0

    engine = _build_local_engine(args)
    dec = engine.route_debug(args.query, namespace=args.namespace)
    print(
        f"Query: {args.query!r}\n"
        f"Selected: {dec.selected_ids}  (abstained={dec.abstained}, "
        f"z0={dec.z_threshold:.3f}, median={dec.median_score:.4f})"
    )
    print(
        f"{'MEM_ID':18s} {'RAW':>7s} {'Z':>7s} {'IDF':>7s} {'NOV':>6s} "
        f"{'SEL':>5s} {'MMR_REJECT':14s} SOURCE"
    )
    for c in dec.candidates[: args.limit]:
        print(
            f"{c.mem_id[:16]:18s} {c.raw_score:7.4f} {c.z_score:7.3f} "
            f"{c.idf_score:7.4f} {c.novelty_scale:6.3f} "
            f"{'YES' if c.selected else 'no':>5s} "
            f"{(c.mmr_rejected_by[:12] if c.mmr_rejected_by else '-'):14s} "
            f"{c.source}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mokv",
        description="Unified Split-KV MoKV CLI tool suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # remember
    p_rem = sub.add_parser("remember", help="Encode text/files into `.mokv` experts")
    p_rem.add_argument("paths", nargs="*", help="Files or directories to ingest")
    p_rem.add_argument("--text", default="", help="Inline text to remember")
    p_rem.add_argument("--source", default="", help="Source label for inline text")
    p_rem.add_argument(
        "--ext",
        default=".cpp,.hpp,.h,.c,.py,.md,.txt,.rs,.ts,.js,.json,.yaml",
        help="Comma-separated file extensions when ingesting directories",
    )
    p_rem.add_argument("--namespace", default="default")
    p_rem.add_argument("--tags", nargs="*", default=[])
    p_rem.add_argument("--endpoint", default="", help="Remote MoKV server URL")
    p_rem.add_argument("--store", default="./mokv_store")
    p_rem.add_argument("--model", default="")
    p_rem.add_argument("--mock", action="store_true")
    p_rem.add_argument("--quant", default="int4", choices=["int4", "k8v4", "int8", "fp16"])
    p_rem.set_defaults(func=cmd_remember)

    # list
    p_ls = sub.add_parser("list", help="List stored `.mokv` experts")
    p_ls.add_argument("--store", default="./mokv_store")
    p_ls.add_argument("--model-id", default="")
    p_ls.add_argument("--namespace", default=None)
    p_ls.add_argument("--endpoint", default="")
    p_ls.set_defaults(func=cmd_list)

    # forget
    p_fg = sub.add_parser("forget", help="Strictly delete a `.mokv` expert")
    p_fg.add_argument("mem_id", help="Memory ID to remove")
    p_fg.add_argument("--store", default="./mokv_store")
    p_fg.add_argument("--model-id", default="")
    p_fg.add_argument("--endpoint", default="")
    p_fg.set_defaults(func=cmd_forget)

    # inspect
    p_in = sub.add_parser(
        "inspect", help="Inspect a `.mokv` file header, layers, and metadata"
    )
    p_in.add_argument("target", help="Path to a `.mokv` file or a mem_id in --store")
    p_in.add_argument("--store", default="./mokv_store")
    p_in.add_argument("--model-id", default="")
    p_in.set_defaults(func=cmd_inspect)

    # export
    p_ex = sub.add_parser(
        "export", help="Export original texts from a store to portable JSONL"
    )
    p_ex.add_argument("-o", "--output", required=True, help="Output JSONL file path")
    p_ex.add_argument("--store", default="./mokv_store")
    p_ex.add_argument("--model-id", default="")
    p_ex.add_argument("--namespace", default=None)
    p_ex.set_defaults(func=cmd_export)

    # import
    p_im = sub.add_parser(
        "import", help="Re-encode portable JSONL into a target model's `.mokv` store"
    )
    p_im.add_argument("input", help="Input JSONL file path")
    p_im.add_argument("--store", default="./mokv_store")
    p_im.add_argument("--model", default="")
    p_im.add_argument("--mock", action="store_true")
    p_im.add_argument("--quant", default="int4", choices=["int4", "k8v4", "int8", "fp16"])
    p_im.add_argument("--namespace", default=None)
    p_im.add_argument("--endpoint", default="")
    p_im.set_defaults(func=cmd_import)

    # route-debug
    p_rd = sub.add_parser(
        "route-debug", help="Inspect MoKV routing scores, MMR, and z-gate decisions"
    )
    p_rd.add_argument("query", help="Query string to route")
    p_rd.add_argument("--store", default="./mokv_store")
    p_rd.add_argument("--model", default="")
    p_rd.add_argument("--mock", action="store_true")
    p_rd.add_argument("--namespace", default=None)
    p_rd.add_argument("--limit", type=int, default=15)
    p_rd.add_argument("--endpoint", default="")
    p_rd.set_defaults(func=cmd_route_debug)

    # serve
    p_sv = sub.add_parser("serve", help="Start standalone OpenAI-compatible MoKV server")
    add_serve_args(p_sv)
    p_sv.set_defaults(func=lambda a: (run_server_from_args(a), 0)[1])

    # repl
    p_rp = sub.add_parser(
        "repl",
        help="Start direct-model folded-evidence coding REPL (read/write/edit/ls/grep)",
    )
    add_repl_args(p_rp)
    p_rp.set_defaults(func=run_repl_from_args)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
