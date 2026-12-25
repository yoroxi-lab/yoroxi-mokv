# Changelog

All notable changes to `yoroxi-mokv` and the accompanying MoKV technical report are documented in this file.

## [0.5.0] — 2026-12-25

### Added
- **Mixed-Precision `k8v4` `.mokv` Format (`QuantFormat.K8V4 = 4`)** (`mokv/format.py`, `mokv/cli.py`, `mokv/repl.py`, `mokv/server.py`, `docs/mokv_format.md`): Quantizes `K` as `INT8_PER_ROW` and `V` as `INT4_G32`, fully backward-compatible with `YRNKV002` v2.
- **Hybrid Sliding-Window RoPE Alignment & Short-Prompt Padding** (`mokv/engine.py`): Automatically binds MoKV to `full_attention` layers on hybrid models with small sliding windows (`sliding_window <= 256`, e.g., `openai/gpt-oss-20b`), analytically RoPE-shifts non-MoKV sliding-window prefix KV by `+total_mem`, left-pads neutral slots when `prefix_len < sliding_window - 1`, and passes explicit `position_ids` — eliminating mid-decode garbling (`0/30` garbled sessions) and short-prompt mask mismatches.
- **Third-Party Public Dataset Evaluation — Stanford SQuAD v1.1 (200 Q × 3 Model Families vs Dense Embedding RAG)** (`scripts/benchmark_squad_v11.py`, `docs/evals/squad_v11.md`, `docs/evals/squad_v11.ja.md`): Directly compared MoKV against `sentence-transformers/all-MiniLM-L6-v2` Dense Embedding RAG and same-router RAG across `google/gemma-4-E2B-it` (`57.8` F1 > `57.3` same-router RAG, fastest at `26.19 s`), `Qwen/Qwen3-0.6B` (`42.0%` > `35.0%` Dense RAG), and `openai/gpt-oss-20b` (`k8v4`, `74.5%` > `71.5%` Dense RAG & `66.5%` same-router RAG), all at `+0` prompt tokens and 100% prefix cache.
- **100% Built-In-Engine Reproducible Benchmark Suite (`benchmarks/RESULTS.md` & `RESULTS.ja.md`)**:
  - Removed all external-server measurements; standardized strictly on `yoroxi-mokv`'s built-in `TransformersMoKVEngine` on a dedicated idle consumer GPU (`RTX 5060 Ti 16 GB`, `PCIe Gen 4 ×4`).
  - **PCIe Gen 4 ×4 H2D Transfer & Large-File Encoding** (`scripts/benchmark_ktls_10trials.py`): `2,790`-line Linux v6.12 `net/tls/tls_sw.c` encoded in `8.41 s` (`-99.64%` prompt), `1.88 ms` p50 PCIe H2D KV transfer (`3.75 GB/s` effective).
  - **Autonomous Multi-File Agent Audit over Linux v6.12 `net/tls/`** (`scripts/benchmark_net_tls_agent.py`, `openai/gpt-oss-20b` MXFP4 + `k8v4`, 3-way × 10 seeds = 30 sessions): Vulnerable transmit-function discovery **`3/10 (30%)` → `8/10 (80%, 2.67×)`** for both `mokv_on_hybrid` and `mokv_on_folded` (zero raw code in context from `read`, `-62%` compactions).
  - **1,000,245-Token Corpus on a 128K-Context Model** (`scripts/benchmark_1m_tokens.py`, `google/gemma-4-E2B-it`, single 16 GB GPU): **`20/20 (100%)`** needle recall across all 10 depth deciles (`0%..100%`), `0/10` FP, `+0` prompt tokens, `0.339 s`/query.
  - **Reversal Curse Avoidance** (`scripts/benchmark_reversal_curse.py`, 30 bilingual facts): **`30/30 (100%)` Forward** and **`30/30 (100%)` Reverse** with zero fine-tuning or `"B is A"` augmentation.
  - Added dark/light-mode Star History chart to `README.md` / `README.ja.md` and newcomer Quick Navigation TOC + term explanations to `RESULTS.md` / `RESULTS.ja.md`.

## [0.4.0] — 2026-12-25

### Added
- **Full Reproducibility & Visual Benchmark Pack (`benchmarks/`)**:
  - `benchmarks/RESULTS.md`: Complete benchmark report with models, test conditions, reproduction commands, and quantitative tables.
  - `benchmarks/raw/`: Sanitized raw JSON outputs for 100-Q 4-way, 10-seed 1,000-query reproducibility (`99.00 ± 0.00 / 100`, `750/750` knowledge, `0/150` FP), KV quantization ablation (`int4`=`int8`=`fp16` at `95/100`), Linux v6.12 `net/tls/tls_sw.c` 10-trial audit (`8/10` vs `4/10`, both `4/10` vs `0/10`), and 3-seed Voxel Pagoda (`3/3` vs `1/3` valid Chrome renders).
  - `benchmarks/assets/`: Visual self-correction Before/After (`FAIL -> PASS`) and 3-seed Voxel Pagoda rendered screenshots embedded in `README.md`, `README.ja.md`, and `benchmarks/RESULTS.md`.
- **Sliding-Window-Safe Default Chunking** (`mokv/chunker.py`): Lowered default `ChunkConfig.max_chars` from `2048` to `1024` (~250–350 tokens) to stay safely below 512-token sliding windows on hybrid models.

## [0.3.1] — 2026-12-25

### Changed
- **License switched to MIT (`SPDX-License-Identifier: MIT`)**: Removed legal restrictions to ensure frictionless adoption in open inference stacks (vLLM, SGLang, HuggingFace, enterprise & academic research), while retaining a clear non-binding **Open Science & Reciprocal Distillation Statement** and attribution request in `README.md`, `README.ja.md`, and the paper.
- Added `CHANGELOG.md` and in-paper **Revision History** across `paper/mokv_paper.{tex,md,ja.md}`.

## [0.3.0] — 2026-12-25

### Added
- **Reproducible 100-Question 4-Way Benchmark** (`scripts/benchmark_100q_4way.py`): Head-to-head comparison of `no_memory`, `rag_top2` (identical retriever), `mokv_int4`, and `full_context` across 100 bilingual questions (40 single-fact, 20 confusable near-duplicates, 15 `v1 -> v2` overwrites, 10 post-forget unlearning checks, 15 unrelated queries), plus `--quant-ablation` (`fp16` vs `int8` vs `int4`).
- **Compound Numeric Token Coalescing** (`mokv/router.py`): Coalesces contiguous ASCII digit tokens (`len >= 2`) into exact high-IDF synthetic numeric tokens so digit-splitting tokenizers (e.g., Gemma-4 splitting `GatewayPolicy-20` into `["2", "0"]`) preserve numeric identifiers (`overwrite` recall `0/15 -> 15/15`).
- **Rank-#1 Recency Mount Ordering** (`mokv/engine.py`): Reverses mounted KV slice order (`mem_slices.reverse()`) while keeping rank-#1 priority for `kv_capacity` budgeting so positional recency aligns with router rank.
- **Optional `secondary_ratio` Gate** (`MoKVRouterConfig.secondary_ratio`, default `0.0`): Optional rank >= 2 relative score floor (e.g., `0.65` lifts `top_k=2` single-fact precision from `81/100` to `95/100`, trading off multi-hop sensitivity).

### Changed / Corrected
- Clarified `"model-agnostic"` -> **`"architecture-agnostic"`** across README and paper (noting `.mokv` binaries are strictly model-bound via `model_identify`, with lossless cross-model migration via `mokv export` / `mokv import`).
- **Honest Latency Correction**: Corrected an earlier live-server benchmark measurement where a wrong API field name left active MoKV routing disabled during decode. Verified true active-MoKV decode speedup from 4,096-entry token-embedding caching as **+9.8%** (`27.78 -> 30.49 tok/s` vs `56.34 tok/s` off), isolating the remaining ~15 ms/step overhead to GPU external-KV transfer / split-KV dispatch.

## [0.2.1] — 2026-12-25

### Added
- Strict `top_k=1` 3-hop mid-decode sequential switching evaluation (`h3 -> h1 -> h2 -> h3`).
- Bilingual natural-language `content_token_filter` A/B benchmark (`N=8` unrelated FP `4/10 -> 0/10`; `N=1,000` prose p95 latency `4.66x` faster at `0.123 ms`).

## [0.2.0] — 2026-12-25

### Added
- **Inverted-Index Candidate Pruning** (`mokv/router.py`): Sub-millisecond routing at `N=1,000` (`0.56 ms` p50) and `8.81 ms` p50 at `N=10,000` in pure Python.
- **Large-Bank Scaling Guards**: Matched-candidate background-std guarding and `log10(N)` `min_raw` floor (`N=10,000` unrelated FP reduced from `20/20` to `3/20` with `10/10` Recall@1 and `0%` stale `v1` co-activation).
- Scaling benchmark script (`scripts/benchmark_scale_n10000.py`), non-coding 2-hop bilingual QA (`4/4 = 100%`), and Zenodo DOI badge (`10.5281/zenodo.25616974`).

## [0.1.0] — 2026-12-25

### Added
- Initial public release of `yoroxi-mokv`: `.mokv` (`YRNKV002` v2) binary format (`int4`/`int8`/`fp16` + RoPE shift), sharded disk store with write-time near-duplicate superseding, model-agnostic IDF + Hidden-State router (Hysteresis, MMR, Novelty Gate), `<|yoroxi_block|>` chunker, `TransformersMoKVEngine` & `MockMoKVEngine`, folded-evidence `mokv repl`, standalone OpenAI-compatible `mokv-server`, CLI tool suite, and initial preprint (Zenodo v1).
