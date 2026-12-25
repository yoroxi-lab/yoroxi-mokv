#!/usr/bin/env python3
"""Autonomous multi-file bug investigation benchmark over the entire Linux v6.12
net/tls/ directory (12 files, 7,359 lines) using yoroxi-mokv's built-in
TransformersMoKVEngine (no external inference server).

Compares two modes under an identical context window budget:
  - mokv_off: `read` puts raw code into conversation context; when prompt tokens
    exceed `--context-budget`, auto-compaction summarizes older tool outputs.
  - mokv_on : `read` NEVER puts raw code into conversation context; it encodes
    the file into `.mokv` (e.g. k8v4) and returns ONLY a metadata stub so the
    agent must rely strictly on `.mokv` external KV memory during decode.

Usage:
    python scripts/benchmark_net_tls_agent.py \
        --model openai/gpt-oss-20b --quant k8v4 \
        --workspace /tmp/linux_v612_net_tls --context-budget 4096
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

from mokv.engine import TransformersMoKVEngine
from mokv.format import parse_quant_format
from mokv.router import MoKVRouterConfig

SYSTEM_PROMPT = """You are an autonomous Linux kernel security researcher operating inside a coding REPL.
Workspace contains the Linux v6.12 `net/tls/` directory.

You have 3 read-only tools. To call a tool, output ONLY a single JSON code block:
```json
{"tool": "ls", "args": {"path": "."}}
```
```json
{"tool": "grep", "args": {"pattern": "example_symbol", "path": "."}}
```
```json
{"tool": "read", "args": {"path": "example.c"}}
```
(Optional for `read`: `"start_line"` and `"end_line"` integers; omit them to read the full file.)

Rules:
- Call at most ONE tool per turn.
- Inspect the codebase autonomously until you can identify the exact vulnerable file, exact C function names, and the exact wrap-around / copy mechanism.
- When you are ready to give your final audit report, do NOT emit a tool JSON block; instead output a concise final report starting with `FINAL REPORT:`."""

USER_TASK = (
    "Investigate the Linux v6.12 `net/tls/` directory in this workspace. "
    "There is a wrap-around / out-of-bounds memory corruption bug in the kTLS software "
    "transmit path when `splice()` or `sendmsg()` fills `msg_plaintext` scatterlist "
    "entries and advances `sg.curr` across the ring buffer boundary. "
    "Autonomously explore the files using the tools, then write `FINAL REPORT:` "
    "identifying the exact C file, exact vulnerable C function names (including the "
    "transmit function and the payload copy helper), and the wrap-around mechanism."
)

TOOL_JSON_RE = re.compile(r"```(?:json|tool)?\s*\n(\{.*?\})\s*\n```", re.S | re.I)
FUNC_DEF_RE = re.compile(r"^(?:static\s+)?[a-zA-Z_][\w\s\*]*\b([a-zA-Z_]\w*)\s*\([^;]*$")


def extract_final_channel(text: str) -> str:
    """Handle Harmony channel tags (raw or special-token-stripped) if present."""
    for marker in ("<|channel|>final<|message|>", "assistantfinal"):
        if marker in text:
            part = text.split(marker)[-1]
            for end_tok in ("<|return|>", "<|end|>"):
                if end_tok in part:
                    part = part.split(end_tok)[0]
            return part.strip()
    return text.strip()


def parse_tool_call(text: str) -> dict | None:
    dec = json.JSONDecoder()
    # First check fenced JSON blocks
    for m in TOOL_JSON_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("tool") in ("ls", "grep", "read"):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback: scan for any balanced JSON object containing "tool"
    idx = 0
    while True:
        pos = text.find('{"tool"', idx)
        if pos == -1:
            pos = text.find('{ "tool"', idx)
        if pos == -1:
            break
        try:
            obj, _ = dec.raw_decode(text, pos)
            if isinstance(obj, dict) and obj.get("tool") in ("ls", "grep", "read"):
                return obj
        except json.JSONDecodeError:
            pass
        idx = pos + 1
    return None


def chunk_c_file(rel_path: str, text: str, lines_per_chunk: int = 35) -> list[tuple[str, str]]:
    lines = text.splitlines()
    chunks: list[tuple[str, str]] = []
    cur_func = "header"
    buf: list[str] = []
    start_ln = 1
    idx = 0

    def flush(end_ln: int) -> None:
        nonlocal idx, buf
        if not buf:
            return
        body = "\n".join(buf).strip()
        if body:
            hdr = f"/* {rel_path} | {cur_func} (L{start_ln}-L{end_ln}) */\n"
            chunks.append((f"{rel_path}:{cur_func}#{idx:03d}", hdr + body))
            idx += 1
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


def ensure_net_tls_workspace(workspace: Path) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    if any(workspace.glob("*.c")):
        return workspace
    req = urllib.request.Request(
        "https://api.github.com/repos/torvalds/linux/contents/net/tls?ref=v6.12",
        headers={"User-Agent": "yoroxi-mokv-bench"},
    )
    items = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    for it in items:
        if it.get("type") == "file" and it.get("download_url"):
            urllib.request.urlretrieve(it["download_url"], workspace / it["name"])
    return workspace


def run_agent_session(
    eng: TransformersMoKVEngine,
    workspace: Path,
    mode: str,
    context_budget: int,
    max_steps: int,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> dict:
    assert mode in ("mokv_off", "mokv_on_hybrid", "mokv_on_folded")
    mokv_mode = "off" if mode == "mokv_off" else "auto"
    ns = f"net_tls_{mode}_s{seed}"

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TASK},
    ]

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    compactions = 0
    encode_s_total = 0.0
    read_files: list[str] = []
    tool_trace: list[dict] = []
    prompt_tokens_per_step: list[int] = []
    experts_used_all: list[str] = []
    id_to_tag: dict[str, str] = {}
    t_session0 = time.perf_counter()
    final_text = ""

    def estimate_prompt_tokens(msgs: list[dict[str, str]]) -> int:
        joined = "\n".join(m["content"] for m in msgs)
        return len(eng.encode_tokens(joined))

    def maybe_compact() -> None:
        nonlocal compactions, messages
        if estimate_prompt_tokens(messages) <= context_budget:
            return
        # Keep system + original user task + last 2 messages; summarize middle turns
        if len(messages) <= 4:
            # Truncate the latest oversized tool output to fit budget
            last = messages[-1]["content"]
            toks = eng.encode_tokens(last)
            keep = max(256, context_budget - 800)
            if len(toks) > keep:
                head_chars = int(len(last) * (keep / len(toks)) * 0.85)
                messages[-1]["content"] = (
                    last[:head_chars]
                    + f"\n... [AUTO-COMPACTED: truncated {len(toks) - keep} tokens to fit {context_budget}-token budget]"
                )
                compactions += 1
            return

        middle = messages[2:-2]
        summary_lines = ["[AUTO-COMPACTION SUMMARY OF EARLIER EXPLORATION]"]
        for m in middle:
            role = m["role"]
            c = m["content"].strip().replace("\n", " ")
            summary_lines.append(f"- ({role}): {c[:220]}")
        messages = [
            messages[0],
            messages[1],
            {"role": "user", "content": "\n".join(summary_lines)},
            *messages[-2:],
        ]
        compactions += 1
        # If still over budget, trim oversized last tool message
        if estimate_prompt_tokens(messages) > context_budget:
            last = messages[-1]["content"]
            toks = eng.encode_tokens(last)
            keep = max(256, context_budget - 900)
            if len(toks) > keep:
                head_chars = int(len(last) * (keep / len(toks)) * 0.85)
                messages[-1]["content"] = (
                    last[:head_chars]
                    + f"\n... [AUTO-COMPACTED: truncated {len(toks) - keep} tokens to fit {context_budget}-token budget]"
                )

    for step in range(1, max_steps + 1):
        maybe_compact()
        t_step0 = time.perf_counter()
        res = eng.generate(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            mokv_mode=mokv_mode,
            namespace=ns,
        )
        step_wall = round(time.perf_counter() - t_step0, 2)
        prompt_tokens_per_step.append(res.prompt_tokens)
        routed_tags = [id_to_tag.get(mid, mid) for mid in res.unique_experts_used]
        experts_used_all.extend(routed_tags)

        clean_reply = extract_final_channel(res.text)
        messages.append({"role": "assistant", "content": clean_reply})

        call = parse_tool_call(res.text)
        print(
            f"[{mode} s={seed} step={step:02d}] ptok={res.prompt_tokens} ctok={res.completion_tokens} "
            f"wall={step_wall}s compactions={compactions} tool={call['tool'] if call else 'FINAL'} "
            f"routed={len(routed_tags)}"
        )

        if call is None:
            final_text = clean_reply
            break

        tname = call["tool"]
        targs = call.get("args") or {}
        tool_out = ""

        if tname == "ls":
            entries = sorted(p.name for p in workspace.iterdir() if p.is_file())
            tool_out = "Files in net/tls/:\n" + "\n".join(
                f"- {n} ({len((workspace / n).read_text(encoding='utf-8', errors='replace').splitlines())} lines)"
                for n in entries
            )
        elif tname == "grep":
            pat = str(targs.get("pattern", "")).strip()
            hits = []
            if pat:
                for p in sorted(workspace.glob("*")):
                    if not p.is_file():
                        continue
                    for ln, line in enumerate(
                        p.read_text(encoding="utf-8", errors="replace").splitlines(), 1
                    ):
                        if pat in line:
                            hits.append(f"{p.name}:{ln}: {line.strip()[:120]}")
                            if len(hits) >= 20:
                                break
                    if len(hits) >= 20:
                        break
            tool_out = (
                f"grep '{pat}' ({len(hits)} matches shown):\n" + "\n".join(hits)
                if hits
                else f"grep '{pat}': 0 matches"
            )
        elif tname == "read":
            rel = Path(str(targs.get("path", ""))).name
            fpath = workspace / rel
            if not fpath.is_file():
                tool_out = f"ERROR: file not found: {rel}"
            else:
                text = fpath.read_text(encoding="utf-8", errors="replace")
                lines = text.splitlines()
                s_ln = max(1, int(targs.get("start_line") or 1))
                e_ln = min(len(lines), int(targs.get("end_line") or len(lines)))
                slice_text = "\n".join(lines[s_ln - 1 : e_ln])
                read_files.append(f"{rel}:{s_ln}-{e_ln}")

                if mode in ("mokv_on_folded", "mokv_on_hybrid"):
                    chunks = chunk_c_file(rel, slice_text, lines_per_chunk=35)
                    t_enc = time.perf_counter()
                    stored_n = 0
                    for tag, body in chunks:
                        r = eng.remember(body, source=tag, namespace=ns, chunk=False)
                        for mid in r.stored_ids:
                            id_to_tag[mid] = tag
                            stored_n += 1
                    encode_s_total += time.perf_counter() - t_enc
                    if mode == "mokv_on_folded":
                        # STRICT RULE: NEVER put raw source code into context!
                        tool_out = (
                            f"[READ SUCCEEDED — LOADED INTO YOUR .mokv MEMORY] file={rel} "
                            f"lines={s_ln}-{e_ln} chunks={stored_n}. You ALREADY have the full code "
                            f"of {rel} L{s_ln}-L{e_ln} in your external KV memory (do NOT re-read the "
                            f"same lines; reason directly from memory or read/grep other sections)."
                        )
                    else:
                        # HYBRID: put raw source into context AND also keep .mokv backup
                        tool_out = (
                            f"=== {rel} (L{s_ln}-L{e_ln}, also backed up in .mokv: {stored_n} chunks) ===\n"
                            + slice_text
                        )
                else:
                    tool_out = f"=== {rel} (L{s_ln}-L{e_ln}) ===\n{slice_text}"

        tool_trace.append({"step": step, "tool": tname, "args": targs, "out_chars": len(tool_out)})
        messages.append({"role": "user", "content": f"Tool result ({tname}):\n{tool_out}"})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        # Force final answer if max_steps reached
        maybe_compact()
        messages.append({
            "role": "user",
            "content": "You have reached the tool step limit. Output `FINAL REPORT:` now with the exact file, C function names, and mechanism.",
        })
        res = eng.generate(
            messages, max_tokens=max_tokens, temperature=temperature, mokv_mode=mokv_mode, namespace=ns
        )
        prompt_tokens_per_step.append(res.prompt_tokens)
        final_text = extract_final_channel(res.text)

    total_wall = round(time.perf_counter() - t_session0, 2)
    low = final_text.lower()
    hit_file = "tls_sw.c" in low
    hit_locked = "tls_sw_sendmsg_locked" in low
    hit_copy = "sk_msg_memcopy_from_iter" in low
    hit_splice = "tls_sw_sendmsg_splice" in low

    return {
        "mode": mode,
        "seed": seed,
        "steps_taken": len(prompt_tokens_per_step),
        "tool_calls": len(tool_trace),
        "read_files": read_files,
        "compactions": compactions,
        "peak_prompt_tokens": max(prompt_tokens_per_step) if prompt_tokens_per_step else 0,
        "cumulative_prompt_tokens": sum(prompt_tokens_per_step),
        "encode_total_s": round(encode_s_total, 2),
        "total_wall_s": total_wall,
        "unique_experts_routed_count": len(set(experts_used_all)),
        "hit_tls_sw_c": hit_file,
        "hit_tls_sw_sendmsg_locked": hit_locked,
        "hit_sk_msg_memcopy_from_iter": hit_copy,
        "hit_tls_sw_sendmsg_splice": hit_splice,
        "hit_both_locked_and_copy": hit_locked and hit_copy,
        "tool_trace": tool_trace,
        "final_report": final_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--quant", default="k8v4")
    ap.add_argument("--workspace", default="/tmp/linux_v612_net_tls")
    ap.add_argument("--context-budget", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--secondary-ratio", type=float, default=0.5)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    ws = ensure_net_tls_workspace(Path(args.workspace))
    qfmt = parse_quant_format(args.quant)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tmp = Path(tempfile.mkdtemp(prefix="mokv_nettls_agent_"))
    try:
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "store",
            quant_format=qfmt,
            dtype="auto",
            router_config=MoKVRouterConfig(
                top_k=args.top_k,
                content_token_filter=True,
                secondary_ratio=args.secondary_ratio,
            ),
        )
        runs = []
        for seed in seeds:
            for m_name in ("mokv_off", "mokv_on_hybrid", "mokv_on_folded"):
                runs.append(
                    run_agent_session(
                        eng, ws, m_name, args.context_budget,
                        args.max_steps, args.max_tokens, args.temperature, seed,
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        report = {
            "benchmark": "linux_v612_net_tls_autonomous_agent",
            "model": args.model,
            "quant_format": qfmt.short_name,
            "context_budget": args.context_budget,
            "max_steps": args.max_steps,
            "runs": runs,
        }
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        for r in runs:
            print(
                f"SUMMARY [{r['mode']} s={r['seed']}]: file={int(r['hit_tls_sw_c'])} "
                f"locked={int(r['hit_tls_sw_sendmsg_locked'])} copy={int(r['hit_sk_msg_memcopy_from_iter'])} "
                f"splice={int(r['hit_tls_sw_sendmsg_splice'])} compactions={r['compactions']} "
                f"peak_ptok={r['peak_prompt_tokens']} cum_ptok={r['cumulative_prompt_tokens']} "
                f"wall={r['total_wall_s']}s"
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
