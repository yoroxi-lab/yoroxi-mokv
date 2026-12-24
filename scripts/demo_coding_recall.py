#!/usr/bin/env python3
"""Multi-turn coding recall & prompt-token reduction demo for yoroxi-mokv.

Runs out-of-the-box in zero-GPU mock mode, or with a real HuggingFace model
via `--model <hf-id-or-path>`.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from mokv.engine import MockMoKVEngine, TransformersMoKVEngine
from mokv.format import parse_quant_format


SAMPLE_HEADERS = [
    (
        "include/session_config.hpp",
        """namespace net {
struct SessionConfig {
    uint16_t max_frame_bytes = 4464;
    uint32_t heartbeat_ms = 2500;
    bool enable_tls = true;
};
} // namespace net""",
    ),
    (
        "include/ring_buffer.hpp",
        """namespace core {
struct RingBufferSpec {
    static constexpr size_t kCapacity = 512;
    uint32_t read_cursor = 0;
    uint32_t write_cursor = 0;
};
} // namespace core""",
    ),
    (
        "include/session_config.hpp (v2)",
        """namespace net {
struct SessionConfig {
    uint32_t max_frame_bytes = 8192;
    uint32_t heartbeat_ms = 2500;
    bool enable_tls = true;
};
} // namespace net""",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="MoKV multi-turn coding recall demo")
    ap.add_argument("--model", default="", help="Optional HuggingFace model ID/path")
    ap.add_argument("--quant", default="int4", choices=["int4", "int8", "fp16"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="mokv_demo_") as tmp:
        store_dir = Path(tmp)
        quant = parse_quant_format(args.quant)
        if args.model:
            engine = TransformersMoKVEngine(
                args.model, store_dir=store_dir, quant_format=quant, device=args.device
            )
        else:
            engine = MockMoKVEngine(store_dir=store_dir, quant_format=quant)

        print(f"Engine: {engine.model_name} (quant={quant.short_name})")
        print("=== Phase 1: Ingesting C++ headers into .mokv store ===")
        total_full_prompt_tokens = 0
        for src, code in SAMPLE_HEADERS:
            res = engine.remember(code, source=src)
            total_full_prompt_tokens += len(engine.encode_tokens(code))
            print(
                f"  remember({src}): stored={res.stored_ids}, "
                f"bytes={res.total_bytes}, superseded={len(res.superseded)}"
            )

        print(f"\nActive experts in store: {len(engine.router)} (v1 was superseded by v2)")

        queries = [
            "What is the type and value of max_frame_bytes in SessionConfig?",
            "What is RingBufferSpec::kCapacity?",
            "What is the capital of France?",  # unrelated => should abstain
        ]
        print("\n=== Phase 2: Short-prompt queries (headers NOT in prompt) ===")
        for q in queries:
            out = engine.generate(
                [{"role": "user", "content": q}], max_tokens=64, mokv_mode="auto"
            )
            saved_pct = (
                100.0
                * total_full_prompt_tokens
                / max(1, total_full_prompt_tokens + out.prompt_tokens)
            )
            print(f"\nQ: {q}")
            print(
                f"  prompt_tokens={out.prompt_tokens} "
                f"(vs {out.prompt_tokens + total_full_prompt_tokens} if headers inlined; "
                f"~{saved_pct:.1f}% prompt reduction)"
            )
            print(f"  experts_used={out.unique_experts_used}")
            print(f"  A: {out.text}")


if __name__ == "__main__":
    main()
