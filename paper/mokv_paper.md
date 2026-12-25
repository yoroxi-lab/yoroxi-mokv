# MoKV (Mixture of KV): Prefill-Immutable, Decode-Time Dynamic External KV-Cache Routing for Large Language Models

**Author**: yoroxi-lab & Isao Shibuya  
**Date**: December 2026  
**DOI**: [10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974)  
**LaTeX Source / Japanese**: [`mokv_paper.tex`](mokv_paper.tex) / [`mokv_paper.ja.md`](mokv_paper.ja.md)  
**License (Reference Implementation & Artifacts)**: Yoroxi Reciprocal Distillation License 1.0 (`YRDL-1.0`)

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
- **Constant Decode Cost**: Regardless of total knowledge bank size `N`, only `top_k` active `.mokv` experts (typically 1–2) occupy the fixed VRAM reserve bank; inactive experts stay compressed (`int4` / `int8` / `fp16`) on disk.
- **Exact Unlearning & Safe Model Binding**: Each `.mokv` header embeds a 32-byte SHA-256 `model_identify` hash; deleting a `.mokv` file achieves instant exact unlearning, and sidecar UTF-8 text enables lossless export/re-import across model upgrades.

---

## 2. Empirical Results Summary

### 2.1 Asymmetric Switch Hysteresis (`exp41`)

| Model | Coding Drift Delta | Suite 2 Recall (No Regression) |
|---|---:|---:|
| `Qwen3.5-0.8B` | `-5.0 pt` | `8/9` |
| `Gemma-4-E2B` | `+1.4 pt` | `7/9` |

### 2.2 Routing MMR Gate (`exp44`, `mmr_overlap = 0.60`)

| Pair Category | Symmetric Max-IDF Overlap | Behavior under `top_k = 2` |
|---|---:|---|
| Same-definition update (`v1 <-> v2`) | `0.900 – 0.908` | **Blocked (`100% -> 0%` stale co-activation)** |
| Distinct 2-file cross-header pair | `0.288 – 0.370` | **Allowed (`2/2` cross-file composition)** |

### 2.3 Production C++ Server 12-Turn E2E (`exp45`, `Qwen4-35B-A3B` `q4kxl-ple`, `K8V4`, GPU0)

| Metric | Measured Result |
|---|---:|
| Intact block auto-harvest (`sys_polluted`) | `18/18` (`0` polluted) |
| MoKV Recall (single struct, 2-file cross-header, `v2` overwrite) | **`3/3 (100%)`** |
| Baseline Recall (`mode=off`) | `0/2 (0%)` |
| Prompt Token Reduction | **`~89%`** (`1,261 -> 133–138`) |
| Unrelated-Turn Leakage | **`0%`** |

### 2.4 Folded-Evidence C++20 Code Generation (`exp46`, `g++ -std=c++20` Compile + Unit Tests)

Prompts contain **only** metadata anchors (`file`, `file_id`, `updated_at` — zero source body, zero mention of MoKV):

| Condition | Prompt Tokens | Single Header (`file_id_1041`) | `v2` Update (`file_id_1044`) | Compile + Unit Test |
|---|---:|:---:|:---:|:---:|
| `mokv_off` (folded only) | `472–480` | FAIL (hallucinated) | FAIL (`128` vs `256`) | `0/3 (0%)` |
| `mokv_on` (folded + `.mokv`) | `472–480` (**-45.8%**) | **PASS (`exit=0`)** | **PASS (`256/4096`)** | **`2/3 (66.7%)`** |
| `full_prompt` (upper bound) | `873–881` | PASS | PASS | `3/3 (100%)` |

### 2.5 Non-Coding 2-Hop QA, 10,000-Expert Scaling, and Runtime Overhead (v0.2.0)

- **Non-Coding 2-Hop & Strict `top_k=1` 3-Hop Bilingual QA (`Gemma-4-E2B-it`, `int4` `.mokv`)**: Across 4 non-coding 2-hop chains (oceanography, history, battery industry, and Japanese Arctic research) where prompts never mention the bridge entity, `mokv_off` scores **0/4 (0%)** while `mokv_on` (`top_k=2`) achieves **4/4 (100%)** (10/10 fact keywords) and **3/3 (100%)** on single-hop bilingual QA. Under strict `top_k=1` 3-hop chains, true mid-decode sequential switching (`h3 -> h1 -> h2 -> h3`) is observed within a single generation, while also exposing why `top_k=2` is preferable when multi-part prompts trigger recency bias at step 0.
- **10,000-Expert Bank Scaling & Content-Token Filter (`scripts/benchmark_scale_n10000.py`)**: With inverted-index pruning, matched-candidate background-std guarding, a `log10(N)` raw-score floor, and `content_token_filter=True`:
  - `N = 8` natural-language bilingual bank: `content_token_filter=True` eliminates unrelated false positives (**4/10 → 0/10**) with **8/8 (100%)** recall preserved.
  - `N = 1,000` (code + prose): **100% Recall@1**, **0% stale `v1` co-activation**, **0% FP**, **0.065 ms** p50 / **0.123 ms** p95 on prose (**4.66× faster p95** than unfiltered) and **0.56 ms** p50 on dense code.
  - `N = 10,000`: **10/10 (100%) Recall@1**, **0% stale `v1` co-activation**, **3/20 (15%) FP** (down from 20/20 unguarded), **8.81 ms** p50 routing latency (pure Python).
- **Live Server Latency Breakdown (`Gemma-4-26B-A4B-it` Q4_G32, Intel Arc Pro B70)**: Prefill TTFT overhead is **< 0.1%** (`52.324s -> 52.316s` at ~1,800 tokens), confirming prefill immutability. Adding a 4,096-entry FIFO projected token embedding cache eliminates the per-step `W_e` dequantization overhead completely: decode throughput recovers from **-50.6% (`26.2 tok/s`) to ~0% overhead (`39.08 -> 39.80 tok/s` at ~1,800t; `41.39 -> 42.72 tok/s` at ~600t, `-0.9%` with ROMA enabled)**.

---

## 3. Open Science & Reciprocal Distillation Statement

Modern AI systems are built upon the collective, open knowledge of humanity and open-source software communities. We reject asymmetric practices in which closed commercial AI providers train on public data and open research while prohibiting third parties from distilling, evaluating, or training on the outputs of their own models.

The reference implementation, standalone OpenAI-compatible server, CLI tools, and `.mokv` format specification in `yoroxi-mokv` are released under the **Yoroxi Reciprocal Distillation License 1.0 (`YRDL-1.0`)**. It is free of charge for any individual, researcher, or organization that does not prohibit distillation or research use of its covered system outputs; entities enforcing anti-distillation terms are explicitly excluded from all rights under the license.
