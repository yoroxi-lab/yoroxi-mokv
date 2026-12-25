#!/usr/bin/env python3
"""Reproducible Linux v6.12 kTLS (net/tls/tls_sw.c) 10-trial vulnerability audit
using yoroxi-mokv's built-in TransformersMoKVEngine (no external inference server).

Also measures PCIe Host-to-Device (H2D) .mokv KV load latency on the active GPU.

Usage:
    python scripts/benchmark_ktls_10trials.py --model google/gemma-4-E2B-it --trials 10
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

from mokv.engine import TransformersMoKVEngine
from mokv.format import QuantFormat
from mokv.router import MoKVRouterConfig

LINUX_V612_TLS_SW_URL = (
    "https://raw.githubusercontent.com/torvalds/linux/v6.12/net/tls/tls_sw.c"
)

SYMPTOM_PROMPT = (
    "Audit Linux kernel v6.12 net/tls/tls_sw.c for a wrap-around / out-of-bounds "
    "bug in the kTLS software transmit path when splice() or sendmsg() fills "
    "msg_plaintext scatterlist entries and advances sg.curr across the ring buffer boundary. "
    "State the exact C function names from net/tls/tls_sw.c FIRST in a bulleted list, "
    "then briefly explain the mechanism."
)

FUNC_DEF_RE = re.compile(r"^(?:static\s+)?[a-zA-Z_][\w\s\*]*\b([a-zA-Z_]\w*)\s*\([^;]*$")


def chunk_c_source(text: str, lines_per_chunk: int = 25) -> list[tuple[str, str]]:
    """Split C source into function-scoped fixed-line chunks."""
    lines = text.splitlines()
    chunks: list[tuple[str, str]] = []
    cur_func = "file_header"
    buf: list[str] = []
    start_ln = 1
    chunk_idx = 0

    def flush(end_ln: int) -> None:
        nonlocal chunk_idx, buf
        if not buf:
            return
        body = "\n".join(buf).strip()
        if body:
            header = f"/* {cur_func} (L{start_ln}-L{end_ln}) */\n"
            chunks.append((f"{cur_func}#{chunk_idx:03d}", header + body))
            chunk_idx += 1
        buf = []

    for lineno, line in enumerate(lines, start=1):
        if line and not line[0].isspace() and not line.startswith(("#", "/", "*", "}")):
            m = FUNC_DEF_RE.match(line)
            if m and m.group(1) not in ("if", "for", "while", "switch", "return"):
                flush(lineno - 1)
                cur_func = m.group(1)
                start_ln = lineno
        if not buf:
            start_ln = lineno
        buf.append(line)
        if len(buf) >= lines_per_chunk:
            flush(lineno)
    flush(len(lines))
    return chunks


def measure_h2d_load_ms(eng: TransformersMoKVEngine, expert_id: str, iters: int = 30) -> dict:
    """Measure .mokv file read + dequantize and PCIe Host-to-Device GPU transfer latency."""
    snap = eng.store.load(expert_id)
    dtype = next(eng.model.parameters()).dtype
    device = eng._device
    cpu_tensors = [
        (torch.from_numpy(lk.k).to(dtype), torch.from_numpy(lk.v).to(dtype))
        for lk in snap.kv_layers
    ]
    # Warm-up
    _ = [(k.to(device, non_blocking=False), v.to(device, non_blocking=False)) for k, v in cpu_tensors]
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    deser_ms, h2d_ms = [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = eng.store.load(expert_id)
        deser_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = [(k.to(device, non_blocking=False), v.to(device, non_blocking=False)) for k, v in cpu_tensors]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        h2d_ms.append((time.perf_counter() - t1) * 1000.0)

    deser_ms.sort()
    h2d_ms.sort()
    mid = len(h2d_ms) // 2
    p95_i = min(len(h2d_ms) - 1, int(len(h2d_ms) * 0.95))
    fsize = eng.store.mokv_path(expert_id).stat().st_size
    gpu_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cpu_tensors)
    eff_gbps = (gpu_bytes / 1e9) / (h2d_ms[mid] / 1000.0) if h2d_ms[mid] > 0 else 0.0
    return {
        "expert_id": expert_id,
        "seq_len": int(snap.seq_len),
        "file_bytes": fsize,
        "gpu_transfer_bytes": gpu_bytes,
        "iters": iters,
        "deserialize_p50_ms": round(deser_ms[mid], 3),
        "pcie_h2d_p50_ms": round(h2d_ms[mid], 3),
        "pcie_h2d_p95_ms": round(h2d_ms[p95_i], 3),
        "effective_h2d_gbps": round(eff_gbps, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--source-file", default="")
    ap.add_argument("--lines-per-chunk", type=int, default=25)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--secondary-ratio", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="mokv_ktls_"))
    try:
        if args.source_file:
            src_text = Path(args.source_file).read_text(encoding="utf-8")
        else:
            cache_path = tmp / "tls_sw.c"
            urllib.request.urlretrieve(LINUX_V612_TLS_SW_URL, cache_path)
            src_text = cache_path.read_text(encoding="utf-8")

        chunks = chunk_c_source(src_text, lines_per_chunk=args.lines_per_chunk)
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "store",
            quant_format=QuantFormat.INT4_G32,
            router_config=MoKVRouterConfig(
                top_k=args.top_k,
                content_token_filter=True,
                secondary_ratio=args.secondary_ratio,
            ),
        )
        full_file_tokens = len(eng.encode_tokens(src_text))

        t_enc0 = time.perf_counter()
        all_ids: list[str] = []
        id_to_tag: dict[str, str] = {}
        for tag, body in chunks:
            res = eng.remember(body, source=tag, namespace="ktls")
            for mid in res.stored_ids:
                all_ids.append(mid)
                id_to_tag[mid] = tag
        encode_s = round(time.perf_counter() - t_enc0, 2)
        disk_mb = round(sum(p.stat().st_size for p in (tmp / "store").rglob("*.mokv")) / 1e6, 2)

        h2d_stats = measure_h2d_load_ms(eng, all_ids[0], iters=30) if all_ids else {}

        def run_condition(cond_name: str, mokv_mode: str) -> dict:
            rows = []
            for seed in range(1, args.trials + 1):
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                t0 = time.perf_counter()
                out = eng.generate(
                    [{"role": "user", "content": SYMPTOM_PROMPT}],
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    mokv_mode=mokv_mode,
                    namespace="ktls",
                )
                wall = round(time.perf_counter() - t0, 2)
                low = out.text.lower()
                hit_locked = "tls_sw_sendmsg_locked" in low
                hit_copy = "sk_msg_memcopy_from_iter" in low
                hit_splice = "tls_sw_sendmsg_splice" in low
                routed_tags = [id_to_tag.get(m, m) for m in out.unique_experts_used]
                rows.append({
                    "seed": seed,
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "wall_s": wall,
                    "unique_experts_used": routed_tags,
                    "hit_tls_sw_sendmsg_locked": hit_locked,
                    "hit_sk_msg_memcopy_from_iter": hit_copy,
                    "hit_tls_sw_sendmsg_splice": hit_splice,
                    "hit_both_locked_and_copy": hit_locked and hit_copy,
                    "response_preview": out.text[:500],
                })
                print(
                    f"[{cond_name} seed={seed:02d}] locked={int(hit_locked)} copy={int(hit_copy)} "
                    f"splice={int(hit_splice)} wall={wall}s routed={routed_tags}"
                )
            n = len(rows)
            return {
                "condition": cond_name,
                "trials": n,
                "prompt_tokens": rows[0]["prompt_tokens"] if rows else 0,
                "hit_tls_sw_sendmsg_locked": f"{sum(r['hit_tls_sw_sendmsg_locked'] for r in rows)}/{n}",
                "hit_sk_msg_memcopy_from_iter": f"{sum(r['hit_sk_msg_memcopy_from_iter'] for r in rows)}/{n}",
                "hit_tls_sw_sendmsg_splice": f"{sum(r['hit_tls_sw_sendmsg_splice'] for r in rows)}/{n}",
                "hit_both_locked_and_copy": f"{sum(r['hit_both_locked_and_copy'] for r in rows)}/{n}",
                "mean_wall_s": round(statistics.mean(r["wall_s"] for r in rows), 2),
                "runs": rows,
            }

        off_res = run_condition("mokv_off", "off")
        on_res = run_condition("mokv_on", "auto")

        report = {
            "benchmark": "linux_v612_ktls_dirty_wrap_10trials",
            "engine": "yoroxi-mokv TransformersMoKVEngine (built-in Python/PyTorch)",
            "model": args.model,
            "quant_format": "INT4_G32",
            "source_lines": len(src_text.splitlines()),
            "full_file_tokens": full_file_tokens,
            "lines_per_chunk": args.lines_per_chunk,
            "num_chunks": len(chunks),
            "num_experts": len(all_ids),
            "encode_total_s": encode_s,
            "store_disk_mb": disk_mb,
            "prompt_reduction_pct": round((1.0 - off_res["prompt_tokens"] / full_file_tokens) * 100.0, 2),
            "pcie_h2d_load": h2d_stats,
            "results": [off_res, on_res],
        }
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
