"""Interactive folded-evidence coding REPL harness powered directly by MoKV.

Runs directly on a local model (TransformersMoKVEngine or MockMoKVEngine)
without an OpenAI HTTP server. Every tool output (`read`, `write`, `edit`,
`ls`, `grep`) is immediately encoded into `.mokv` external memory; the active
prompt only carries compact metadata anchors (`ev_id`, filename, timestamp)
and the most recent conversation turns.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .engine import BaseMoKVEngine, MockMoKVEngine, TransformersMoKVEngine
from .format import parse_quant_format
from .router import MoKVRouterConfig

_TOOL_CALL_RE = re.compile(
    r"```(?:json|tool)?\s*\n(\{.*?\})\s*\n```", re.S | re.I
)

_SYSTEM_PROMPT = """You are a concise coding assistant operating inside a MoKV folded-evidence REPL.
Available tools (emit a single ```json block if you need to call one):
- {"tool": "ls", "args": {"path": "."}}
- {"tool": "grep", "args": {"pattern": "...", "path": "."}}
- {"tool": "read", "args": {"path": "relative/path"}}
- {"tool": "write", "args": {"path": "relative/path", "content": "..."}}
- {"tool": "edit", "args": {"path": "relative/path", "old": "...", "new": "..."}}
When you already have enough context to answer or write code, reply directly without a tool block."""


@dataclass
class FoldedEvidenceRef:
    """Compact prompt-side anchor pointing to a `.mokv`-stored artifact."""

    ev_id: str
    kind: str  # "file" | "ls" | "grep" | "turn"
    label: str
    updated_at: str
    summary: str
    raw_tokens: int
    mem_ids: list[str] = field(default_factory=list)


class MoKVReplHarness:
    """Direct-model coding REPL with immediate `.mokv` folding of all tool outputs."""

    def __init__(
        self,
        engine: BaseMoKVEngine,
        workspace: str | Path = ".",
        namespace: str = "repl",
        keep_recent_turns: int = 2,
        max_tool_steps: int = 4,
    ) -> None:
        self.engine = engine
        self.workspace = Path(workspace).resolve()
        self.namespace = namespace
        self.keep_recent_turns = max(1, keep_recent_turns)
        self.max_tool_steps = max(1, max_tool_steps)
        self.evidence: list[FoldedEvidenceRef] = []
        self.recent_turns: list[tuple[str, str]] = []  # (user, assistant)
        self._ev_seq = 0
        self._turn_seq = 0

    def _next_ev_id(self, prefix: str = "ev") -> str:
        self._ev_seq += 1
        return f"{prefix}_{self._ev_seq:04d}"

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _resolve_safe_path(self, rel_path: str) -> Path:
        p = (self.workspace / rel_path).resolve()
        try:
            p.relative_to(self.workspace)
        except ValueError as exc:
            raise ValueError(f"Path escapes workspace root: {rel_path!r}") from exc
        return p

    def _fold_into_mokv(
        self, kind: str, label: str, body: str, summary: str
    ) -> FoldedEvidenceRef:
        ev_id = self._next_ev_id("file_id" if kind == "file" else kind)
        ts = self._now_iso()
        tagged = (
            f'[evidence kind="{kind}" file="{label}" file_id="{ev_id}" '
            f'updated_at="{ts}"]\n{body}'
        )
        raw_toks = len(self.engine.encode_tokens(tagged))
        res = self.engine.remember(
            tagged,
            namespace=self.namespace,
            source=f"{label}#{ev_id}",
            chunk=False,
        )
        # Replace older folded entry with same (kind, label) and forget orphaned experts
        kept: list[FoldedEvidenceRef] = []
        for e in self.evidence:
            if e.kind == kind and e.label == label:
                for old_mid in e.mem_ids:
                    if old_mid not in res.stored_ids:
                        self.engine.forget(old_mid)
            else:
                kept.append(e)
        self.evidence = kept
        ref = FoldedEvidenceRef(
            ev_id=ev_id,
            kind=kind,
            label=label,
            updated_at=ts,
            summary=summary,
            raw_tokens=raw_toks,
            mem_ids=list(res.stored_ids),
        )
        self.evidence.append(ref)
        return ref

    # --- 4 Minimal Tools: read / write(edit) / ls / grep ---

    MAX_FILE_BYTES = 1_048_576  # 1 MiB safety cap

    def tool_read(self, path: str) -> FoldedEvidenceRef:
        p = self._resolve_safe_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        if p.stat().st_size > self.MAX_FILE_BYTES:
            raise ValueError(f"File exceeds {self.MAX_FILE_BYTES} bytes limit: {path}")
        content = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(self.workspace).as_posix()
        n_lines = content.count("\n") + 1
        return self._fold_into_mokv(
            "file", rel, content, f"lines={n_lines} bytes={len(content)}"
        )

    def tool_read_doc(
        self, path: str, max_chunk_chars: int = 2400, max_chunks: int = 400
    ) -> list[FoldedEvidenceRef]:
        """Read a large document (LaTeX/Markdown/text), split into section chunks,
        encode each chunk into `.mokv`, and keep only a compact Table of Contents
        in the prompt."""
        p = self._resolve_safe_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        content = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(self.workspace).as_posix()

        # Split by LaTeX \section/\subsection or Markdown #/## headings
        heading_re = re.compile(
            r"(?m)^(?:\\(?:sub)?section\*?\{([^}]+)\}|#{1,3}\s+(.+))$"
        )
        matches = list(heading_re.finditer(content))
        sections: list[tuple[str, str]] = []
        if matches:
            if matches[0].start() > 0:
                preamble = content[: matches[0].start()].strip()
                if len(preamble) >= 80:
                    sections.append(("Preamble / Abstract", preamble))
            for idx, m in enumerate(matches):
                title = (m.group(1) or m.group(2) or f"Section {idx + 1}").strip()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
                body = content[m.start() : end].strip()
                if body:
                    sections.append((title, body))
        else:
            sections.append((rel, content))

        # Subdivide oversized sections on paragraph boundaries
        from .chunker import _split_long_block

        refs: list[FoldedEvidenceRef] = []
        for title, body in sections:
            pieces = _split_long_block(body, max_chunk_chars)
            for pi, piece in enumerate(pieces):
                if len(refs) >= max_chunks:
                    break
                part_title = f"{title} (part {pi + 1}/{len(pieces)})" if len(pieces) > 1 else title
                ref = self._fold_into_mokv(
                    "doc",
                    f"{rel} :: {part_title}",
                    piece,
                    f"chars={len(piece)}",
                )
                refs.append(ref)
            if len(refs) >= max_chunks:
                break
        return refs

    def tool_write(self, path: str, content: str) -> FoldedEvidenceRef:
        p = self._resolve_safe_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        rel = p.relative_to(self.workspace).as_posix()
        n_lines = content.count("\n") + 1
        return self._fold_into_mokv(
            "file", rel, content, f"written lines={n_lines} bytes={len(content)}"
        )

    def tool_edit(self, path: str, old: str, new: str) -> FoldedEvidenceRef:
        if not old:
            raise ValueError("'old' snippet must be non-empty")
        p = self._resolve_safe_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        text = p.read_text(encoding="utf-8")
        if old not in text:
            raise ValueError(f"Target snippet not found in {path}")
        updated = text.replace(old, new, 1)
        p.write_text(updated, encoding="utf-8")
        rel = p.relative_to(self.workspace).as_posix()
        n_lines = updated.count("\n") + 1
        return self._fold_into_mokv(
            "file", rel, updated, f"edited lines={n_lines} bytes={len(updated)}"
        )

    def tool_ls(self, path: str = ".") -> FoldedEvidenceRef:
        p = self._resolve_safe_path(path)
        if not p.is_dir():
            raise NotADirectoryError(f"Directory not found: {path}")
        entries = sorted(
            f"{e.name}{'/' if e.is_dir() else ''}"
            for e in p.iterdir()
            if not e.name.startswith(".")
        )
        rel = p.relative_to(self.workspace).as_posix()
        body = "\n".join(entries) if entries else "(empty)"
        return self._fold_into_mokv("ls", rel, body, f"entries={len(entries)}")

    def tool_grep(
        self, pattern: str, path: str = ".", max_matches: int = 50
    ) -> FoldedEvidenceRef:
        if len(pattern) > 256:
            raise ValueError("Regex pattern exceeds 256-character limit")
        p = self._resolve_safe_path(path)
        rx = re.compile(pattern)
        hits: list[str] = []
        files = [p] if p.is_file() else sorted(p.rglob("*"))
        for f in files:
            if f.is_symlink() or not f.is_file():
                continue
            try:
                resolved = f.resolve()
                rel_path = resolved.relative_to(self.workspace)
            except ValueError:
                continue
            if any(part.startswith(".") for part in rel_path.parts):
                continue
            try:
                if resolved.stat().st_size > self.MAX_FILE_BYTES:
                    continue
                raw = resolved.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                lines = raw.decode("utf-8", errors="replace").splitlines()
            except OSError:
                continue
            rel = rel_path.as_posix()
            for idx, ln in enumerate(lines, start=1):
                if rx.search(ln):
                    hits.append(f"{rel}:{idx}: {ln.strip()}")
                    if len(hits) >= max_matches:
                        break
            if len(hits) >= max_matches:
                break
        body = "\n".join(hits) if hits else "(no matches)"
        return self._fold_into_mokv(
            "grep", f"grep:{pattern}", body, f"matches={len(hits)}"
        )

    def execute_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "read":
            ref = self.tool_read(str(args["path"]))
        elif name == "write":
            ref = self.tool_write(str(args["path"]), str(args["content"]))
        elif name == "edit":
            ref = self.tool_edit(
                str(args["path"]), str(args["old"]), str(args["new"])
            )
        elif name == "ls":
            ref = self.tool_ls(str(args.get("path", ".")))
        elif name == "grep":
            ref = self.tool_grep(
                str(args["pattern"]), str(args.get("path", "."))
            )
        else:
            raise ValueError(f"Unknown tool: {name!r}")
        return (
            f'Stored into .mokv: kind="{ref.kind}" file="{ref.label}" '
            f'file_id="{ref.ev_id}" updated_at="{ref.updated_at}" ({ref.summary})'
        )

    def _build_messages(self, user_input: str) -> list[dict[str, str]]:
        ev_lines = [
            f'- kind="{e.kind}" file="{e.label}" file_id="{e.ev_id}" '
            f'updated_at="{e.updated_at}" ({e.summary})'
            for e in self.evidence
        ]
        ev_section = (
            "Available folded evidence (bodies stored externally):\n"
            + ("\n".join(ev_lines) if ev_lines else "(none yet)")
        )
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": f"{_SYSTEM_PROMPT}\n\n{ev_section}"}
        ]
        for u, a in self.recent_turns[-self.keep_recent_turns :]:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": user_input})
        return msgs

    def total_folded_tokens(self) -> int:
        return sum(e.raw_tokens for e in self.evidence)

    def _archive_old_turns(self) -> None:
        while len(self.recent_turns) > self.keep_recent_turns:
            u, a = self.recent_turns.pop(0)
            self._turn_seq += 1
            self._fold_into_mokv(
                "turn",
                f"turn_{self._turn_seq:03d}",
                f"User: {u}\nAssistant: {a}",
                f"archived_turn={self._turn_seq}",
            )

    def step(
        self, user_input: str, max_tokens: int = 384, temperature: float = 0.0
    ) -> dict[str, Any]:
        """Run one interactive turn (with optional autonomous tool calls)."""
        cur_input = user_input
        tool_trace: list[str] = []
        last_res = None

        for _ in range(self.max_tool_steps):
            msgs = self._build_messages(cur_input)
            last_res = self.engine.generate(
                msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                mokv_mode="auto",
                namespace=self.namespace,
            )
            m = _TOOL_CALL_RE.search(last_res.text)
            if not m:
                break
            try:
                call = json.loads(m.group(1))
            except json.JSONDecodeError:
                break
            if not isinstance(call, dict) or "tool" not in call:
                break
            tname = str(call["tool"])
            targs = call.get("args") if isinstance(call.get("args"), dict) else {}
            try:
                note = self.execute_tool(tname, targs)
            except Exception as exc:
                note = f"Tool error ({tname}): {exc}"
            tool_trace.append(note)
            joined = "\n".join(f"[tool_result] {t}" for t in tool_trace)
            cur_input = f"{user_input}\n\n{joined}"

        assert last_res is not None
        self.recent_turns.append((user_input, last_res.text))
        self._archive_old_turns()

        folded_toks = self.total_folded_tokens()
        denom = max(1, last_res.prompt_tokens + folded_toks)
        saved_pct = 100.0 * folded_toks / denom
        return {
            "reply": last_res.text,
            "prompt_tokens": last_res.prompt_tokens,
            "folded_tokens": folded_toks,
            "saved_pct": round(saved_pct, 1),
            "experts_used": last_res.unique_experts_used,
            "total_experts": len(self.engine.router),
            "tool_trace": tool_trace,
            "elapsed_ms": round(last_res.elapsed_ms, 1),
        }


def add_repl_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model", default="", help="HuggingFace model ID or local path (direct load)"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Run with zero-GPU MockMoKVEngine"
    )
    parser.add_argument("--workspace", default=".", help="Workspace root directory")
    parser.add_argument("--store", default="./work/repl_store", help=".mokv store dir")
    parser.add_argument(
        "--quant", default="int4", choices=["int4", "k8v4", "int8", "fp16"]
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--namespace", default="repl")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--keep-turns", type=int, default=2)


def run_repl_from_args(args: argparse.Namespace) -> int:
    quant = parse_quant_format(args.quant)
    rcfg = MoKVRouterConfig(top_k=args.top_k)
    if args.mock or not args.model:
        engine: BaseMoKVEngine = MockMoKVEngine(
            store_dir=args.store,
            model_name=args.model or "mock-mokv-tiny",
            quant_format=quant,
            router_config=rcfg,
        )
    else:
        engine = TransformersMoKVEngine(
            model_id_or_path=args.model,
            store_dir=args.store,
            quant_format=quant,
            device=args.device,
            router_config=rcfg,
        )

    harness = MoKVReplHarness(
        engine=engine,
        workspace=args.workspace,
        namespace=args.namespace,
        keep_recent_turns=args.keep_turns,
    )
    print(
        f"yoroxi-mokv interactive REPL (model={engine.model_name}, "
        f"workspace={harness.workspace}, quant={quant.short_name})"
    )
    print(
        "Commands: /read <file>, /ls [dir], /grep <pat> [dir], /status, /route <q>, /exit"
    )

    while True:
        try:
            line = input("\nmokv> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return 0
        if line == "/status":
            print(
                f"evidence={len(harness.evidence)} folded_tokens={harness.total_folded_tokens()} "
                f"experts={len(engine.router)} recent_turns={len(harness.recent_turns)}"
            )
            for e in harness.evidence:
                print(f"  {e.ev_id}  [{e.kind}]  {e.label}  ({e.summary})")
            continue
        if line.startswith("/read-doc "):
            try:
                refs = harness.tool_read_doc(line[10:].strip())
                toks = sum(r.raw_tokens for r in refs)
                print(f"Folded document into {len(refs)} .mokv chunks ({toks} total tokens)")
            except Exception as exc:
                print(f"Error: {exc}")
            continue
        if line.startswith("/read "):
            try:
                ref = harness.tool_read(line[6:].strip())
                print(f"Folded into .mokv: {ref.ev_id} ({ref.label}, {ref.summary}, {ref.raw_tokens} tok)")
            except Exception as exc:
                print(f"Error: {exc}")
            continue
        if line.startswith("/ls"):
            arg = line[3:].strip() or "."
            try:
                ref = harness.tool_ls(arg)
                print(f"Folded into .mokv: {ref.ev_id} ({ref.label}, {ref.summary})")
            except Exception as exc:
                print(f"Error: {exc}")
            continue
        if line.startswith("/grep "):
            parts = line[6:].strip().split(None, 1)
            pat = parts[0]
            target = parts[1] if len(parts) > 1 else "."
            try:
                ref = harness.tool_grep(pat, target)
                print(f"Folded into .mokv: {ref.ev_id} ({ref.summary})")
            except Exception as exc:
                print(f"Error: {exc}")
            continue
        if line.startswith("/route "):
            dec = engine.route_debug(line[7:].strip(), namespace=harness.namespace)
            print(f"Selected: {dec.selected_ids} (abstained={dec.abstained}, z0={dec.z_threshold:.2f})")
            continue

        res = harness.step(line)
        for tr in res["tool_trace"]:
            print(f"  [tool] {tr}")
        print(res["reply"])
        print(
            f"[prompt: {res['prompt_tokens']} tok | folded: {res['folded_tokens']} tok "
            f"({res['saved_pct']}% saved) | active .mokv: {len(res['experts_used'])}/{res['total_experts']} "
            f"| {res['elapsed_ms']} ms]"
        )
