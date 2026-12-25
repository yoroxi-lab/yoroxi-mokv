# MoKV (Mixture of KV): Prefill-Immutable, Decode-Time Dynamic External KV-Cache Routing for Large Language Models

**Author**: yoroxi-lab & Isao Shibuya  
**Date**: December 2026  
**DOI**: [10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974)  
**LaTeX Source / Japanese**: [`mokv_paper.tex`](mokv_paper.tex) / [`mokv_paper.ja.md`](mokv_paper.ja.md)  
**License (Reference Implementation & Artifacts)**: MIT License (`SPDX-License-Identifier: MIT`; see Section 3 for non-binding Open Science Statement)

---

## Abstract

Equipping Large Language Models (LLMs) with dynamic external knowledge typically forces a trade-off between prompt-injection Retrieval-Augmented Generation (RAG) — which bloats context length, degrades long-context attention, and invalidates prefix caches — and parameter adaptation (LoRA / fine-tuning), which requires costly training and impedes instant forgetting. Prior KV-cache reuse methods (e.g., Prompt Cache, TurboRAG, CacheBlend) reduce prefill compute but still bind retrieved KV chunks statically at **prefill** time.

We introduce **MoKV (Mixture of KV)**, a model-agnostic, training-free external memory architecture that leaves prefill completely untouched and instead dynamically routes quantized external KV-cache experts (`.mokv` files) during **decode**, analogous to Mixture-of-Experts (MoE) routing for FFN layers. To make decode-time dynamic KV switching reliable without per-model tuning, we present four lightweight, model-agnostic controls:
1. **Saturating Residual-Novelty Gate** suppressing self-echo from open prompts,
2. **Asymmetric Switch Hysteresis** with an empty-step grace period preventing expert dropout during code generation,
3. **Routing MMR Gate** exploiting an empirically observed `+0.54` IDF-overlap separation to block stale version co-activation (`100% -> 0%`) under `top_k >= 2`, and
4. **Write-Time Near-Duplicate Superseding**.

Across dense, hybrid, and MoE models (`Qwen3.5-0.8B`, `Gemma-4-E2B`, and `Qwen4-35B-A3B` on a production C++ inference server), MoKV achieves **100% multi-turn coding recall (`3/3`)** with **~89% prompt token reduction (`1,261 -> 133–138` tokens)** and **0% leakage** on unrelated turns, while keeping prefix caches 100% intact.

---

## 1. Architecture Overview

```
Prompt Tokens ──► [Unmodified Prefill] ──► Immutable Prompt KV Cache (Prefix Cache 100% intact)
                                                    │
                                                    ▼  (Decode Step t)
Rolling Window (W=16) ──► [MoKV Router] ──► Select top_k `.mokv` Experts
                             ├─ Dynamic Z-Gate + Score Floors (min_raw=0.14, min_margin=0.03)
                             ├─ Saturating Residual-Novelty Gate (tau=0.35)
                             ├─ Asymmetric Switch Hysteresis (hyst_z=0.65, margin=0.04, grace=3)
                             └─ Routing MMR Gate (mmr_overlap=0.60)
                                                    │
                                                    ▼
                           Fixed Reserve Bank (1024 slots) + Orthogonal RoPE Shift R(p + Δ) = R(Δ)R(p)
                                                    │
                                                    ▼
                                         Split-KV Decode Attention
```

- **Zero Prefill Intervention**: Prompt tokens and prefix-cache trees are never modified.
- **Constant Decode Cost**: Regardless of total knowledge bank size `N`, only `top_k` active `.mokv` experts (typically 1–2) occupy the fixed VRAM reserve bank; inactive experts stay compressed (`int4` / `k8v4` / `int8` / `fp16`) on disk.
- **Exact Unlearning & Safe Model Binding**: Each `.mokv` header embeds a 32-byte SHA-256 `model_identify` hash; deleting a `.mokv` file achieves instant exact unlearning, and sidecar UTF-8 text enables lossless export/re-import across model upgrades.

---

## 2. Empirical Results Summary

### 2.1 Asymmetric Switch Hysteresis

| Model | Coding Drift Delta | Suite 2 Recall (No Regression) |
|---|---:|---:|
| `Qwen3.5-0.8B` | `-5.0 pt` | `8/9` |
| `Gemma-4-E2B` | `+1.4 pt` | `7/9` |

### 2.2 Routing MMR Gate (`mmr_overlap = 0.60`)

| Pair Category | Symmetric Max-IDF Overlap | Behavior under `top_k = 2` |
|---|---:|---|
| Same-definition update (`v1 <-> v2`) | `0.900 – 0.908` | **Blocked (`100% -> 0%` stale co-activation)** |
| Distinct 2-file cross-header pair | `0.288 – 0.370` | **Allowed (`2/2` cross-file composition)** |

### 2.3 Initial C++ Server 12-Turn E2E (`Qwen4-35B-A3B` `q4kxl-ple`, `K8V4`, v0.1.0)

| Metric | Measured Result |
|---|---:|
| Intact block auto-harvest (`sys_polluted`) | `18/18` (`0` polluted) |
| MoKV Recall (single struct, 2-file cross-header, `v2` overwrite) | **`3/3 (100%)`** |
| Baseline Recall (`mode=off`) | `0/2 (0%)` |
| Prompt Token Reduction | **`~89%`** (`1,261 -> 133–138`) |
| Unrelated-Turn Leakage | **`0%`** |

### 2.4 Folded-Evidence C++20 Code Generation (`g++ -std=c++20` Compile + Unit Tests, v0.1.0)

Prompts contain **only** metadata anchors (`file`, `file_id`, `updated_at` — zero source body, zero mention of MoKV):

| Condition | Prompt Tokens | Single Header (`file_id_1041`) | `v2` Update (`file_id_1044`) | Compile + Unit Test |
|---|---:|:---:|:---:|:---:|
| `mokv_off` (folded only) | `472–480` | FAIL (hallucinated) | FAIL (`128` vs `256`) | `0/3 (0%)` |
| `mokv_on` (folded + `.mokv`) | `472–480` (**-45.8%**) | **PASS (`exit=0`)** | **PASS (`256/4096`)** | **`2/3 (66.7%)`** |
| `full_prompt` (upper bound) | `873–881` | PASS | PASS | `3/3 (100%)` |

### 2.5 Reproducible Built-In Engine Benchmarks (`v0.5.0`)

All evaluations below run strictly on `yoroxi-mokv`'s built-in `TransformersMoKVEngine` on a dedicated idle consumer GPU (**NVIDIA GeForce RTX 5060 Ti 16 GB**, `PCIe Gen 4 ×4`, Intel Core i9-12900, 128 GB DRAM), with public reproduction scripts and raw JSON logs in [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md):

- **100-Question 4-Way Comparison & 10-Seed Reproducibility (`google/gemma-4-E2B-it`, 75 active experts)**:
  - `no_memory`: **24/100** (`0/75` knowledge), `27.5` prompt tokens, `46.38s` wall; across **10 seeds (`T=0.2`, 1,000 queries)**: **`24.00 ± 0.00 / 100`** (`0/750` knowledge).
  - `rag_top2` (identical retriever): **99/100** (`75/75` knowledge), `68.3` prompt tokens (+148%), `20.13s`.
  - **`mokv_int4` (`top_k=1`)**: **99/100** (**`75/75 = 100%`** knowledge, `10/10` exact unlearning, `0/15` unrelated FP), **`27.5` prompt tokens (+0%)**, **`18.09s` (1.11× faster than RAG, 3.04× faster than Full-Context)**; across **10 seeds (`T=0.2`, 1,000 queries)**: **`99.00 ± 0.00 / 100`** (**`750/750 = 100.0%`** knowledge recall, **`0/150 = 0.0%`** FP, mean `18.36s`/100q).
  - `full_context`: **97/100** (`74/75` knowledge), `2,364.5` prompt tokens (+8,500%), `55.02s`.
- **KV Quantization Ablation (`fp16` vs `int8` vs `int4`, plus preliminary simulated low-bit probe)**:
  - Shipped `.mokv` formats (`top_k=2`): `int4` (**95/100**, `14.94 MB`, **2.60× smaller**) = `int8` (`95/100`, `22.33 MB`) = `fp16` (`95/100`, `38.88 MB`) — **0.0% accuracy degradation**.
  - *Preliminary simulated probe (in-memory fake-quant; not yet serialized in `.mokv` binary format)* at `top_k=1`: `fp16` = `k8v4` = `int4` = `int3` = `k4v2` = `k3v2` = **`int2` (`99/100` / `75/75`)**, corresponding to **`5.33×`** theoretical raw KV compression vs `fp16`.
- **10,000-Expert Bank Scaling & Content-Token Filter (`scripts/benchmark_scale_n10000.py`)**:
  - `N = 8` prose: `content_token_filter=True` cuts unrelated FP **4/10 -> 0/10** (`8/8` recall).
  - `N = 1,000` prose: **100% Recall**, **0% FP**, **0.065 ms** p50 / **0.123 ms** p95 (**4.66× faster p95**).
  - `N = 10,000` code: **10/10 (100%) Recall@1**, **0% stale `v1` co-activation**, **3/20 (15%) FP**, **8.81 ms** p50 (pure Python).
- **PCIe Gen 4 ×4 H2D Transfer Latency (Linux v6.12 `net/tls/tls_sw.c`, 2,790 lines / 27,824 tokens)**:
  - `142` `int4` chunks encoded in **`8.41 s`** (`253.31 MB`); query prompt reduced by **`-99.64%`** (`100` vs `27,824` tok).
  - Disk read + CPU dequantize: **`4.49 ms`** p50; **PCIe Gen 4 ×4 H2D transfer: `1.88 ms` p50 / `1.92 ms` p95** (`3.75 GB/s` effective per 383-token chunk).
- **Autonomous Multi-File Linux v6.12 `net/tls/` Agent Audit (3-Way × 10 Seeds = 30 Sessions, `openai/gpt-oss-20b` MXFP4 + `k8v4`)**:
  - Auditing all 12 files (`7,359` lines) under a strict 2,048-token auto-compaction budget with hybrid sliding-window (`window=128`) RoPE alignment yields **`0/30` garbled sessions** and boosts vulnerable transmit-function discovery from **`3/10 (30%)`** (`mokv_off`, `3.40` compactions) to **`8/10 (80%, 2.67×)`** for both `mokv_on_hybrid` and zero-code-in-context `mokv_on_folded` (which also cuts auto-compactions by **`-62%`**, `3.40 -> 1.30`).
- **1,000,245-Token Corpus on a 128K-Context Model (`google/gemma-4-E2B-it`, single 16 GB GPU)**:
  - `3,000` `int4` chunks (`8.26 GB`, `425.0 s` encode) → **`20/20 (100%)`** needle recall across all 0–100% depths, **`0/10` FP**, **`+0` prompt tokens (`30.0` tok)**, **`0.339 s`/query** (faster than same-router RAG at `0.352 s`; `full_context` impossible on a 128K model).
- **Reversal Curse Verification (`google/gemma-4-E2B-it`, 30 bilingual facts)**:
  - `no_memory`: `0/30` Forward / `0/30` Reverse; **`mokv_int4`**: **`30/30 (100%)` Forward & `30/30 (100%)` Reverse** with `+0` prompt tokens (`23.7` vs `52.5` for RAG).
- **Third-Party Public Dataset Evaluation — Stanford SQuAD v1.1 (200 Questions × 3 Model Families vs Dense Embedding RAG, [`docs/evals/squad_v11.md`](../docs/evals/squad_v11.md))**:
  - Across 200 independent Wikipedia paragraphs spanning 4 dense articles (~50 confusable paragraphs/article) compared against `all-MiniLM-L6-v2` (22M) Dense RAG and same-router RAG:
    - `google/gemma-4-E2B-it` (`int4`): `mokv_int4_top1` **`57.8` F1** (`115/200`, **`26.19 s` fastest**) > `mokv_router_rag` `57.3` F1 (`26.97 s`) vs `dense_embedding_rag` `61.5` F1 (`28.84 s`).
    - `Qwen/Qwen3-0.6B` (`int4`, `--no-think`): `mokv_int4_top1` **`84/200 (42.0%)`** substring accuracy (**beats both** Dense RAG `35.0%` & same-router RAG `33.0%`; F1 `26.1` vs `30.5`/`28.0`).
    - `openai/gpt-oss-20b` (20B MoE, `k8v4`): `mokv_k8v4_top1` **`149/200 (74.5%)`** substring accuracy (**beats both** Dense RAG `71.5%` & same-router RAG `66.5%`; F1 `56.5` vs `64.2`/`60.5`, `-149 s` faster than `no_memory`).
  - All 3 model families run at **`+0` prompt tokens**, **100% prefix cache**, and **zero external embedding model**.

---

## 3. Open Science & Reciprocal Distillation Statement

The reference implementation, standalone OpenAI-compatible server, CLI/REPL tools, and `.mokv` format specification in `yoroxi-mokv` are released under the permissive **MIT License** (`SPDX-License-Identifier: MIT`) to ensure frictionless adoption across open inference engines, research labs, and commercial deployments.

**Non-binding author statement**: While no legal restrictions are imposed beyond the MIT License, we find it deeply regrettable if services or organizations that enforce anti-distillation terms or impede open AI research rely on open work such as this. Whenever MoKV's code, architecture, or findings are used in inference systems, models, or training pipelines, we strongly request clear attribution to `yoroxi-mokv` and DOI `10.5281/zenodo.25616974`.

---

## 4. Revision History

| Version | Date | Summary of Changes |
|---|---|---|
| `v0.1.0` (Zenodo v1) | 2026-12-25 | Initial public preprint and reference implementation (`.mokv` `YRNKV002` v2, Hysteresis, MMR, Novelty Gate, 12-turn C++ E2E, folded-evidence C++20 code generation). |
| `v0.2.0` | 2026-12-25 | Added inverted-index `N=10,000` scaling benchmark (`scripts/benchmark_scale_n10000.py`), matched-candidate std guard, `log10(N)` raw-score floor, non-coding 2-hop bilingual QA (`4/4`), and Zenodo DOI. |
| `v0.2.1` | 2026-12-25 | Added strict `top_k=1` 3-hop sequential mid-decode switching verification and bilingual natural-language `content_token_filter` A/B (`N=8` FP `4/10 -> 0/10`, `N=1,000` prose p95 `4.66x` speedup). |
| `v0.3.0` | 2026-12-25 | Added reproducible 100-question 4-way benchmark (`scripts/benchmark_100q_4way.py`, `99/100` / `75/75` at `top_k=1`), KV quantization ablation (`int4` = `int8` = `fp16` at `95/100`, `2.60x` smaller), compound numeric token coalescing, rank-#1 recency mount ordering, `architecture-agnostic` clarification, and honest correction of active-MoKV decode cache speedup (`+9.8%` to `+12.1%`). |
| `v0.3.1` (Zenodo v2) | 2026-12-25 | Switched license to MIT with non-binding Open Science & Reciprocal Distillation Statement; added `CHANGELOG.md` and in-paper Revision History. |
| `v0.5.0` | 2026-12-25 | Standardized all benchmarks on built-in `TransformersMoKVEngine` (idle RTX 5060 Ti 16 GB, PCIe Gen 4 ×4, `1.88 ms` p50 H2D); added `k8v4` (`K=int8, V=int4`) & hybrid sliding-window RoPE alignment with short-prompt padding (`openai/gpt-oss-20b`: `0/30` garbled); added 10-seed 3-way Linux v6.12 `net/tls/` 12-file agent audit (`30% -> 80%`, `-62%` compactions), 1,000,245-token corpus on 128K-context model (`20/20 = 100%`, `0/10` FP, `+0` tok, `0.339 s`/q), Reversal Curse (`30/30` Forward & `30/30` Reverse), preliminary simulated 2-bit/3-bit KV probe (fake-quant, not yet serialized: `int2` `99/100`, `5.33×` theoretical compression), and public Stanford SQuAD v1.1 200-Q evaluation vs Dense Embedding RAG across 3 model families (`docs/evals/squad_v11.md`: `Gemma-4-E2B` `57.8` F1, `Qwen3-0.6B` `42.0%` > `35.0%` Dense RAG, `gpt-oss-20b` `74.5%` > `71.5%` Dense RAG). |
