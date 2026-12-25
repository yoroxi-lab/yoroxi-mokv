# yoroxi-mokv — Unified Split-KV MoKV (Mixture of KV)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616974.svg)](https://doi.org/10.5281/zenodo.25616974)

> **Dynamic, training-free, zero-embedding external memory for LLMs — read 1,000,000+ tokens on a 128K-context model and a single 16 GB consumer GPU, without lengthening prompts, breaking prefix caches, or hitting the Reversal Curse.**

[日本語版 README はこちら (README.ja.md)](README.ja.md) | [Full Benchmark Report (benchmarks/RESULTS.md)](benchmarks/RESULTS.md)

### At a Glance (Measured on a Single Idle RTX 5060 Ti 16 GB)

- **1,000,245 Tokens on a 128K-Context Model (`google/gemma-4-E2B-it`, `7.6×` Beyond Context Limit)**: **`20/20 (100%)`** recall across all 0–100% depths (EN + JA), **`0/10` FP**, **`+0` prompt tokens**, **`0.339 s`/query** (`full_context` impossible).
- **Zero Reversal Curse (`google/gemma-4-E2B-it`, `A → B` & `B → A`)**: Store `"A is B"` once → **`30/30 (100%)` Forward** & **`30/30 (100%)` Reverse** with zero fine-tuning or `"B is A"` augmentation.
- **Zero Training & Zero External Embedding Model / Vector DB**: No LoRA, no embedding model, no vector DB — store quantized `.mokv` KV files on disk (`int4` / `k8v4` / `int8` / `fp16`) per model for instant recall and exact unlearning (`rm <id>.mokv`), with lossless cross-model migration via `mokv export` / `mokv import`.
- **100% Immutable Prefill & Prefix Cache**: Prompt length never grows (`+0` tokens); prefix-cache trees stay 100% intact.
- **Near-Zero Latency Overhead (Faster Than RAG on Single-Fact & 1M-Token Queries)**: Sub-millisecond routing (`0.065 ms` p50 at `N=1,000`), **`1.88 ms` p50** PCIe Gen 4 ×4 H2D KV transfer, and faster end-to-end wall time than same-retriever RAG (`18.09 s` vs `20.13 s` on 100-Q; `0.339 s` vs `0.352 s` at 1M tokens).
- **Autonomous Multi-File Kernel Audit (`openai/gpt-oss-20b` MXFP4 + `k8v4`, 2K Context Budget)**: Over all 12 files (`7,359` lines) of Linux v6.12 `net/tls/` (30 sessions), MoKV boosts vulnerable transmit-function discovery **`30% → 80% (2.67×)`** while cutting auto-compactions by **`-62%`**.

---

## Why MoKV?

Traditional ways of giving LLMs new knowledge all carry structural trade-offs:

| Capability | RAG / Prompt Injection | LoRA / Fine-Tuning | **MoKV (Unified Split-KV)** |
|---|:---:|:---:|:---:|
| **Prompt Bloat** | Yes (grows with context) | No | **No (`+0` prompt tokens)** |
| **Prefix Cache Intact** | No (mutates prompt) | Yes | **Yes (100% immutable prefill)** |
| **Zero Training / Fine-Tuning** | Yes | No (GPU hours) | **Yes (zero training)** |
| **Zero External Embedding / Vector DB** | No (needs embedder + DB) | Yes | **Yes (self-contained `.mokv` files)** |
| **Zero Reversal Curse (`B → A`)** | Yes | No (fails without augmentation) | **Yes (`30/30 = 100%` Reverse)** |
| **Exceeds Model Max Context (1M on 128K)** | Partial (prompt still grows) | Yes | **Yes (`1,000,245` tok, `20/20 = 100%`)** |
| **Instant Exact Unlearning** | Easy | Hard | **Instant (`rm <id>.mokv`)** |

**Unified Split-KV MoKV** stores knowledge as quantized, RoPE-aligned **`.mokv`** KV-cache experts on disk. During inference:
1. **Prefill stays completely untouched** — prompt tokens and prefix-cache trees are never mutated.
2. **Decode dynamically routes `.mokv` experts** — just like MoE routes FFN experts per token, MoKV routes only the relevant `top_k` `.mokv` experts (typically 1–2) into a small fixed KV reserve bank at decode time.
3. **Architecture-agnostic & format-generic** — works across dense, MoE, and hybrid Transformer architectures (e.g., Qwen, Gemma, Llama, GPT-OSS) and supports `int4`, `k8v4`, `int8`, and `fp16` `.mokv` storage. (Each `.mokv` binary is strictly bound to its originating model via `model_identify`; migrating across models uses lossless `mokv export` / `mokv import` from UTF-8 sidecars.)

---

## Benchmark Highlights

All benchmarks are run exclusively on `yoroxi-mokv`'s built-in Python/PyTorch engine (`TransformersMoKVEngine`) on a dedicated idle consumer GPU (`RTX 5060 Ti 16 GB`, `PCIe Gen 4 ×4`, 0 background GPU processes). Full methodology, hardware specs, reproduction commands, and raw JSON outputs are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md) ([日本語版](benchmarks/RESULTS.ja.md)).

- **100-Question 4-Way & 10-Seed Reproducibility (`google/gemma-4-E2B-it`, 1,000 queries at `T=0.2`)**: `mokv_int4` (`top_k=1`) achieves **`99.00 ± 0.00 / 100`** (**`750/750 = 100%`** knowledge recall, **`0/150 = 0%`** unrelated FP, **`0`** stale `v1` leaks, **`100%`** exact unlearning) at **+0 prompt tokens**, running faster than both same-retriever RAG (`18.09 s` vs `20.13 s`) and Full-Context (`55.02 s`).
- **Zero-Loss `int4` Quantization**: `int4` (`14.94 MB`), `int8` (`22.33 MB`), and `fp16` (`38.88 MB`) achieve identical **`95/100`** accuracy (`2.60×` disk savings).
- **Large-Scale Router (`N = 1,000 .. 10,000`)**: `content_token_filter=True` eliminates natural-language false positives (`40% -> 0%`) and speeds up `N=1,000` p95 routing by **`4.66×`** (`0.123 ms`).
- **Large-File Encoding & PCIe Gen 4 ×4 H2D Transfer (`Linux v6.12 net/tls/tls_sw.c`, 2,790 lines / 27,824 tokens)**: Encodes the entire file into `142` `int4` `.mokv` chunks in **`8.41 s`** (**`-99.64%`** query prompt tokens), with **`1.88 ms` p50** PCIe H2D KV transfer (`3.75 GB/s` effective).
- **Autonomous Multi-File Agent Audit (`Linux v6.12 net/tls/`, 12 files / 7,359 lines, `openai/gpt-oss-20b` MXFP4 + `k8v4`, 10 seeds × 3-way = 30 sessions)**: Under a 2,048-token auto-compaction budget on a single 16 GB GPU, both `mokv_on_hybrid` and `mokv_on_folded` (zero raw code in context from `read`) boost vulnerable transmit-function discovery from **`3/10 (30%)` → `8/10 (80%, 2.67×)`**, with `mokv_on_folded` cutting auto-compactions by **`-62%`** (`3.40 -> 1.30`) and **0/30** garbled outputs.
- **1,000,245-Token Corpus on a 128K-Context Model (`google/gemma-4-E2B-it`, single 16 GB GPU)**: Encodes `3,000` unique chunks (`7.6×` max context, `8.26 GB` on disk in `int4`) and achieves **`20/20 (100%)`** needle recall across all 10 depth deciles (`0%..100%`, EN + JA) with **`0/10` FP**, **`+0` prompt tokens**, and **`0.339 s`/query** (faster than same-retriever RAG at `0.352 s`; `full_context` impossible).
- **Zero Reversal Curse (`google/gemma-4-E2B-it`, `A -> B` & `B -> A`, 30 bilingual facts)**: Stores forward-only sentences once and achieves **`30/30 (100%)` Forward** and **`30/30 (100%)` Reverse** with zero fine-tuning or `"B is A"` augmentation.
- **Third-Party Public Dataset — Stanford SQuAD v1.1 (200 Q × 3 Model Families vs Dense Embedding RAG, [docs/evals/squad_v11.md](docs/evals/squad_v11.md))**: Across `google/gemma-4-E2B-it` (`57.8` F1 > `57.3` same-router RAG, fastest at `26.19 s`), `Qwen/Qwen3-0.6B` (**`42.0%`** > `35.0%` Dense RAG), and `openai/gpt-oss-20b` (`k8v4`, **`74.5%`** > `71.5%` Dense RAG & `66.5%` same-router RAG), MoKV runs at **`+0` prompt tokens**, **100% prefix cache**, and **zero external embedding model**.

---

## Key Features

- **Compact binary `.mokv` (`YRNKV002` v2) format**: Deterministic sharded on-disk KV store supporting `int4` (group-32), `k8v4` (`K=int8, V=int4`), `int8` (per-row), and `fp16` quantization with 32-byte `model_identify` binding.
- **Empirically tuned MoKV Router**:
  - Dynamic z-score gating (`z0`) + raw-score and median-margin floors
  - **Saturating Residual-Novelty Gate** (`novelty_tau = 0.35`) to prevent self-echo
  - **Asymmetric Switch Hysteresis** (`hyst_z = 0.65`, `switch_margin = 0.04`, `grace_steps = 3`) for decode stability
  - **Routing MMR Gate** (`mmr_overlap = 0.60`) blocking stale `v1` co-activation in `top_k >= 2`
  - **Write-Time Near-Duplicate Superseding** (`supersede_jaccard = 0.70`) keeping code/fact updates clean
- **Standalone OpenAI-Compatible Server (`mokv-server`)**: Zero web-framework dependencies (stdlib `ThreadingHTTPServer`), supporting `/v1/chat/completions` (streaming & non-streaming) plus `/v1/mokv/{remember,list,forget,route-debug}`.
- **Complete CLI Tool Suite (`mokv`)**: `repl`, `remember`, `list`, `forget`, `inspect`, `export`, `import`, `route-debug`, and `serve`.

---

## Quick Start

### 1. Install

```bash
# Core library + CLI + zero-GPU mock server
pip install -e .

# With PyTorch + HuggingFace Transformers backend
pip install -e ".[torch]"
```

### 2. Try Immediately (Zero-GPU Mock Mode)

```bash
# Start standalone OpenAI-compatible server in mock mode
mokv serve --mock --store ./work/demo_store --port 8080

# In another terminal: ingest a file or inline text
mokv remember --endpoint http://127.0.0.1:8080 --text "struct SessionConfig { uint16_t max_retries = 4; uint32_t timeout_ms = 5000; };" --source session.hpp

# List and debug routing
mokv list --endpoint http://127.0.0.1:8080
mokv route-debug "What is the type of max_retries in SessionConfig?" --endpoint http://127.0.0.1:8080

# Query via standard OpenAI Chat Completions API
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-mokv-tiny","messages":[{"role":"user","content":"What is max_retries in SessionConfig?"}]}'
```

### 3. Try the Direct-Model Folded-Evidence Coding REPL (No HTTP Server Needed)

```bash
# Zero-GPU mock mode
mokv repl --mock --workspace .

# Direct HuggingFace model (read/write/edit/ls/grep immediately fold into .mokv)
mokv repl --model Qwen/Qwen3.5-0.8B --quant int4 --workspace ./my_project
```

### 4. Run Standalone OpenAI-Compatible Server with a Real Model

```bash
mokv serve --model Qwen/Qwen3.5-0.8B --quant int4 --store ./work/qwen_store --port 8080
```

### 5. Inspect Any `.mokv` File

```bash
mokv inspect /path/to/store/<model_identify>/ab/cd/abcd....mokv
```

### 6. Migrate Memories Across Models

`.mokv` files are bound to a specific model via `model_identify` (SHA-256). When switching models, export the portable text records and re-encode them for the new model:

```bash
mokv export --store ./work/old_store -o memories.jsonl
mokv import memories.jsonl --model google/gemma-4-E2B-it --store ./work/new_store
```

---

## Repository Layout

```
yoroxi-mokv/
├── mokv/
│   ├── format.py      # .mokv (YRNKV002 v2) binary reader/writer + int4/k8v4/int8/fp16 + RoPE shift
│   ├── store.py       # Sharded disk store + sidecar metadata + write-time superseding
│   ├── router.py      # Model-agnostic IDF + Hidden-State router (Hysteresis + MMR + Novelty)
│   ├── chunker.py     # <|yoroxi_block|> boundary-aware chunker & write gate
│   ├── engine.py      # Unified Split-KV MoKV engines (Transformers + Mock)
│   ├── repl.py        # Direct-model folded-evidence coding REPL (read/write/edit/ls/grep)
│   ├── server.py      # Standalone OpenAI-compatible HTTP server
│   └── cli.py         # `mokv` CLI tool suite
├── paper/
│   ├── mokv_paper.tex   # arXiv / Zenodo LaTeX preprint draft
│   ├── mokv_paper.md    # Markdown preview of the paper (English)
│   └── mokv_paper.ja.md # Markdown preview of the paper (Japanese)
├── scripts/
│   ├── benchmark_100q_4way.py     # Reproducible 100-Q 4-way (RAG vs MoKV) & quant ablation benchmark
│   ├── benchmark_scale_n10000.py  # Zero-GPU N=12..10,000 router scaling & latency benchmark
│   ├── benchmark_ktls_10trials.py # Linux v6.12 net/tls/tls_sw.c encoding & PCIe H2D latency benchmark
│   ├── benchmark_net_tls_agent.py # 3-way autonomous multi-file agent audit over Linux v6.12 net/tls/
│   ├── benchmark_1m_tokens.py     # 1,000,000-token corpus recall benchmark on a 128K-context model
│   ├── benchmark_reversal_curse.py# Bidirectional A->B vs B->A Reversal Curse benchmark (30 facts)
│   ├── demo_coding_recall.py      # Multi-turn coding recall & prompt-reduction demo
│   └── verify_format_compat.py    # Binary `.mokv` round-trip verification across quant formats
├── benchmarks/
│   ├── RESULTS.md              # Full benchmark report (English: hardware, PCIe, tables, raw JSON)
│   ├── RESULTS.ja.md           # Full benchmark report (Japanese)
│   └── raw/                    # Reproducible raw JSON benchmark outputs
├── docs/
│   ├── architecture.md          # Unified Split-KV MoKV architecture & routing parameters
│   └── mokv_format.md           # `.mokv` binary format specification
└── tests/
    └── test_mokv.py             # Unit + HTTP server E2E test suite
```

## Documentation

- [Benchmark Results & Raw Data (English: benchmarks/RESULTS.md)](benchmarks/RESULTS.md) / [日本語 (benchmarks/RESULTS.ja.md)](benchmarks/RESULTS.ja.md)
- [Changelog / Revision History](CHANGELOG.md)
- [Architecture & Routing Guide](docs/architecture.md)
- [`.mokv` Binary Format Specification](docs/mokv_format.md)
- [Preprint on Zenodo (DOI: 10.5281/zenodo.25616974)](https://doi.org/10.5281/zenodo.25616974) / [LaTeX](paper/mokv_paper.tex) / [English Markdown](paper/mokv_paper.md) / [日本語 Markdown](paper/mokv_paper.ja.md)

## Citation

If you use or build upon MoKV, please cite:

```bibtex
@misc{shibuya2026mokv,
  author       = {Shibuya, Isao and {yoroxi-lab}},
  title        = {{MoKV (Mixture of KV): Prefill-Immutable, Decode-Time Dynamic External KV-Cache Routing for Large Language Models}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.4.0},
  doi          = {10.5281/zenodo.25616974},
  url          = {https://doi.org/10.5281/zenodo.25616974}
}
```

## License & Open Science Statement

**MIT License** (`SPDX-License-Identifier: MIT`) — see [LICENSE](LICENSE) for full terms.

`yoroxi-mokv` is intentionally licensed under the permissive **MIT License** with no legal restrictions on commercial, closed-source, or research use. We do not impose legally binding conditions beyond standard MIT copyright notice retention.

**Non-binding author statement**: While we place no legal restriction on who may use this work, we find it deeply regrettable if organizations or services that enforce anti-distillation terms or otherwise impede open AI research and competition rely on open work such as this. If you incorporate MoKV's implementation, architecture, or ideas into a model, training pipeline, inference engine, or service, we strongly appreciate clear attribution to `yoroxi-mokv` and [DOI: 10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974).

## Star History

<a href="https://www.star-history.com/#yoroxi-lab/yoroxi-mokv&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=yoroxi-lab/yoroxi-mokv&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=yoroxi-lab/yoroxi-mokv&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=yoroxi-lab/yoroxi-mokv&type=Date" />
 </picture>
</a>
