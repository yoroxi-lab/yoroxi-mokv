# Changelog

All notable changes to `yoroxi-mokv` and the accompanying MoKV technical report are documented in this file.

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
