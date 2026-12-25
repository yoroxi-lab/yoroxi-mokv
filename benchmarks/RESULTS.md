# MoKV Benchmark Results & Reproducibility Report

[日本語版レポートはこちら (RESULTS.ja.md)](RESULTS.ja.md)

This document summarizes all pure-MoKV empirical benchmarks, specifying the **exact hardware (GPU / VRAM / CPU / DRAM), models, test methodology, reproduction commands, measured outputs, raw JSON logs (`benchmarks/raw/`), and rendered screenshots (`benchmarks/assets/`)**.

---

## Test Hardware Environments

All benchmarks were executed on consumer/workstation-class local hardware (no datacenter GPU clusters):

| Environment | GPU & VRAM | CPU | System DRAM | Benchmarks Run |
|---|---|---|---|---|
| **Host A (CUDA)** | NVIDIA GeForce RTX 5060 Ti (**16 GB VRAM**, single GPU per run) | Intel Core i9-12900 (12th Gen) | 128 GB (123 GiB usable) | `google/gemma-4-E2B-it` (100-Q 4-way, 10-seed 1,000-Q, quant ablation, `mokv repl`, Vision QA); `Qwen4-35B-A3B` (Linux v6.12 kTLS 10-trial audit, Voxel Pagoda 3-seed); `N=10,000` CPU router benchmark |
| **Host B (Level Zero)** | Intel Arc Pro B70 (**32 GB VRAM**) | Intel Core i3-12100 (12th Gen) | 64 GB (61 GiB usable) | `Gemma-4-26B-A4B-it` (`Q4_G32`) live server prefill TTFT & decode latency breakdown |

---

## 1. 100-Question Independent 4-Way Comparison & 10-Seed Reproducibility

- **Model**: `google/gemma-4-E2B-it` (`bfloat16` weights, `int4` `.mokv` KV experts)
- **Methodology**: 75 active experts stored in `.mokv` across 5 evaluation axes (100 questions total):
  - 40 single-fact bilingual questions (science, history, battery engineering, Japanese planetary exploration)
  - 20 confusable near-duplicate pairs (`SentinelNode-10-Alpha` vs `SentinelNode-10-Beta`, etc.)
  - 15 version overwrites (`v1 -> v2`, verifying exact `v2` recall and `0` stale `v1` leaks)
  - 10 post-forget unlearning checks (verifying deleted secrets never leak)
  - 15 unrelated general-knowledge queries (10 EN + 5 JA, measuring false-positive expert activation)
- **Fairness**: `rag_top2` and `mokv_int4` share the **exact same retriever** (`MoKVRouter` with `content_token_filter=True`), isolating prompt-text injection vs decode-time KV injection.
- **Reproduce**:
  ```bash
  python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --top-k 1
  ```
- **Raw Data**: [benchmark_100q_4way.json](raw/benchmark_100q_4way.json) | [benchmark_100q_10seed.json](raw/benchmark_100q_10seed.json)

### 1.1 Single-Run 4-Way Comparison (`temperature = 0.0`)

| Condition | Overall (100) | Knowledge (75) | Single (40) | Confusable (20) | Overwrite (15) | Forget (10) | Unrelated (15) | Unrelated FP | Mean Prompt Tok | Total Wall (100q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_memory` | 24/100 | 0/75 (0.0%) | 0/40 | 0/20 | 0/15 | 10/10 | 14/15 | 0/15 | 27.5 | 46.38 s |
| `rag_top2` (same retriever) | **99/100** | **75/75 (100%)** | 40/40 | 20/20 | 15/15 | 10/10 | 14/15 | 0/15 | 68.3 (+148%) | 20.13 s |
| **`mokv_int4` (`top_k=1`)** | **99/100** | **75/75 (100%)** | **40/40** | **20/20** | **15/15** | **10/10** | **14/15** | **0/15** | **27.5 (+0%)** | **18.09 s (fastest)** |
| `mokv_int4` (`top_k=2`, `sr=0.65`) | 95/100 | 71/75 (94.7%) | 36/40 | 20/20 | 15/15 | 10/10 | 14/15 | 0/15 | 27.5 (+0%) | 18.19 s |
| `full_context` (upper bound) | 97/100 | 74/75 (98.7%) | 40/40 | 19/20 | 15/15 | 10/10 | 13/15 | 0/15 | 2,364.5 (+8,500%) | 55.02 s |

### 1.2 10-Seed Reproducibility (`temperature = 0.2`, 10 seeds = 1,000 queries per condition)

| Condition | Seeds (`1..7, 42, 123, 2026`) | Overall Mean ± Std (100) | Knowledge Recall (750) | Unrelated FP (150) | Mean Wall (100q) |
|---|---:|---:|---:|---:|---:|
| `no_memory` | 10 | `24.00 ± 0.00` | `0/750 (0.0%)` | `0/150 (0.0%)` | 47.34 s |
| **`mokv_int4` (`top_k=1`)** | **10** | **`99.00 ± 0.00`** | **`750/750 (100.0%)`** | **`0/150 (0.0%)`** | **18.36 s** |

---

## 2. KV Quantization Ablation (`fp16` vs `int8` vs `int4`)

- **Model**: `google/gemma-4-E2B-it` (`top_k=2`, `secondary_ratio=0.65`, same 100-question benchmark)
- **Reproduce**:
  ```bash
  python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --top-k 2 --secondary-ratio 0.65 --quant-ablation
  ```
- **Raw Data**: [benchmark_quant_ablation.json](raw/benchmark_quant_ablation.json)

| Format | Overall (100) | Knowledge (75) | Unrelated FP | `.mokv` Disk Size (75 Experts) | Compression vs `fp16` | Total Wall (100q) |
|---|---:|---:|---:|---:|---:|---:|
| **`int4` (`INT4_G32`)** | **95/100** | **71/75 (94.7%)** | **0/15** | **14.94 MB** | **2.60× smaller** | **18.19 s** |
| `int8` (`INT8_PER_ROW`) | 95/100 | 71/75 (94.7%) | 0/15 | 22.33 MB | 1.74× smaller | 18.25 s |
| `fp16` (`FP16`) | 95/100 | 71/75 (94.7%) | 0/15 | 38.88 MB | 1.00× | 18.28 s |

---

## 3. Large-Scale Router Stress Test (`N = 12 .. 10,000`) & Content-Token Filter

- **Methodology**: Synthetic + real natural-language EN/JA banks up to `N = 10,000` experts (pure Python router).
- **Reproduce**:
  ```bash
  python scripts/benchmark_scale_n10000.py
  ```

| Bank | `content_token_filter` | Recall@1 | Stale `v1` Co-Act | Unrelated FP | Routing p50 | Routing p95 |
|---|---|---:|---:|---:|---:|---:|
| `N = 8` (EN/JA prose) | `False` | 8/8 (100%) | — | 4/10 (40%) | — | — |
| `N = 8` (EN/JA prose) | **`True`** | **8/8 (100%)** | — | **0/10 (0%)** | — | — |
| `N = 1,000` (EN/JA prose) | `False` | 8/8 (100%) | — | 0/10 (0%) | 0.143 ms | 0.573 ms |
| `N = 1,000` (EN/JA prose) | **`True`** | **8/8 (100%)** | — | **0/10 (0%)** | **0.065 ms** | **0.123 ms (4.66×)** |
| `N = 1,000` (dense code) | `True` | 10/10 (100%) | 0% | 0/20 (0%) | 0.56 ms | — |
| `N = 10,000` (dense code) | `True` | 10/10 (100%) | 0% | 3/20 (15%) | 8.81 ms | — |

---

## 4. Real-World OSS Kernel Audit — Linux v6.12 `net/tls/tls_sw.c` (10 Trials Each)

- **Model**: `Qwen4-35B-A3B` (`Q4`, `temperature = 0.2`, `seeds = 1..10`)
- **Methodology**: Stored pre-patch Linux v6.12 `net/tls/tls_sw.c` (2,790 lines, ~22,000 tokens) into 25-line function-scoped `.mokv` chunks. Queried with a **129-token symptom-only prompt (-99.4% prompt reduction)** describing the `splice()` / `msg_plaintext` / `sg.curr` wrap-around vulnerability (CVE-2026-145930 "Dirty Wrap") **without mentioning the CVE ID or pasting any source code**.
- **Raw Data**: [benchmark_ktls_10trials.json](raw/benchmark_ktls_10trials.json)

| Condition | Trials | `tls_sw_sendmsg_locked` | `sk_msg_memcopy_from_iter` | Both Identified |
|---|---:|---:|---:|---:|
| `mokv_off` | 10 | 4/10 (40%) | 0/10 (0%) | **0/10 (0%)** |
| **`mokv_on` (25-line chunks)** | **10** | **8/10 (80%)** | **4/10 (40%)** | **4/10 (40%)** |

*(Router precision on `Gemma-4-E2B-it` / 66 chunks: pinpointed the exact 3 vulnerable chunks `tls_sw_sendmsg_splice#19`, `tls_sw_sendmsg_locked#21`, `tls_sw_sendmsg_locked#22`.)*

---

## 5. Visual Benchmarks — Voxel Pagoda (3-Seed Comparison & Autonomous Visual Self-Correction)

### 5.1 Zero-Hint Autonomous Visual Self-Correction (`Browser -> Vision -> Self-Fix -> .mokv`)

- **Models**: `Qwen4-35B-A3B` (code generation & self-debugging) + `google/gemma-4-E2B-it` native Vision (visual QA) + Headless Chrome
- **Flow**:
  1. Initial Three.js `InstancedMesh` pagoda rendered dark gray because the generated code set `vertexColors: true` alongside `setColorAt()`.
  2. Headless Chrome captured the render; `Gemma-4-E2B-it` Vision autonomously reported **`Verdict: FAIL`** (*monochrome dark gray/black silhouette*).
  3. Given only the Vision QA report and code snippet (zero human hints), `Qwen4-35B-A3B` removed `vertexColors: true`, re-rendered in Chrome (color PNG size **218 KB → 695 KB, 3.2×**), and `Gemma-4-E2B-it` Vision verified **`Verdict: PASS`**.

| Before Self-Correction (Vision: `FAIL` — Monochrome Silhouette) | After Autonomous Self-Fix (Vision: `PASS` — Vibrant Colors) |
|---|---|
| ![Before self-correction](assets/visual_self_correction_before.png) | ![After self-correction](assets/visual_self_correction_after.png) |

### 5.2 Voxel Pagoda 3-Seed Generation (`mokv_off` vs `mokv_on`, `temperature = 0.2`, `seeds ∈ {42, 123, 2026}`)

- **Model**: `Qwen4-35B-A3B` (`max_tokens = 14000`, identical single-file HTML prompt, +0 extra prompt tokens)
- **Raw Data**: [benchmark_pagoda_3seed.json](raw/benchmark_pagoda_3seed.json)
- **Result**: `mokv_off` produced a valid Chrome 3D render in **1/3 seeds (33%)** (`seed=42` timed out, `seed=2026` blank), whereas `mokv_on` produced rich 3D renders in **3/3 seeds (100%)**:

| `mokv_off` (`seed=123`, only valid render of 3) | `mokv_on` (`seed=42`) |
|---|---|
| ![mokv_off seed 123](assets/pagoda_3seed_off_s123.png) | ![mokv_on seed 42](assets/pagoda_3seed_on_s42.png) |

| `mokv_on` (`seed=123`) | `mokv_on` (`seed=2026`) |
|---|---|
| ![mokv_on seed 123](assets/pagoda_3seed_on_s123.png) | ![mokv_on seed 2026](assets/pagoda_3seed_on_s2026.png) |
