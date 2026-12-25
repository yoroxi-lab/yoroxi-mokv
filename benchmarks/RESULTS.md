# MoKV Benchmark Results & Reproducibility Report

[日本語版レポートはこちら (RESULTS.ja.md)](RESULTS.ja.md) | [README](../README.md) | [Paper](../paper/mokv_paper.md)

## What is MoKV? (30-Second Overview)

**MoKV (Mixture of KV)** gives an LLM external knowledge **without adding text to the prompt, without invalidating the prefix cache, and without fine-tuning**:

1. Knowledge (facts, documents, source code) is pre-encoded once into compact, quantized Key-Value cache files on disk (**`.mokv` experts**).
2. At inference time, **prefill (prompt processing) stays 100% unchanged** (`+0` prompt tokens).
3. During **decode (token generation)**, a lightweight router dynamically selects the most relevant `top_k` `.mokv` experts (typically 1–2) and attaches their KV tensors directly into Attention. Deleting a `.mokv` file erases that knowledge immediately.

All benchmarks below were run exclusively on **`yoroxi-mokv`'s built-in Python/PyTorch engine (`TransformersMoKVEngine`)** on a **dedicated, completely idle consumer GPU** (0 background GPU processes, no external inference servers) so that every number can be independently reproduced from this repository.

---

## Test Hardware & Execution Environment

| Item | Specification |
|---|---|
| **GPU & VRAM** | NVIDIA GeForce RTX 5060 Ti (**16 GB VRAM**, dedicated idle GPU: 0 other processes) |
| **PCIe Link** | **PCIe Gen 4 ×4** (theoretical unidirectional ~7.8 GB/s; directly relevant to Host-to-Device `.mokv` KV transfers) |
| **CPU** | Intel Core i9-12900 (12th Gen) |
| **System DRAM** | 128 GB (123 GiB usable) |
| **Inference Engine** | `yoroxi-mokv` built-in `TransformersMoKVEngine` (PyTorch + HuggingFace Transformers, no external server) |
| **Model** | `google/gemma-4-E2B-it` (`bfloat16` weights) |

---

## 1. 100-Question 4-Way Comparison & 10-Seed Reproducibility (1,000 Queries)

### Test Design
We store 75 active knowledge items in `.mokv` (`int4`) and evaluate **100 questions across 5 axes**:
- **Single-fact (40)**: bilingual EN/JA facts (deep-sea probes, historical archives, battery specs, Japanese planetary probes)
- **Confusable pairs (20)**: near-duplicate entities that differ by one token (e.g., `SentinelNode-10-Alpha` vs `SentinelNode-10-Beta`)
- **Version overwrites (15)**: facts stored as `v1`, then updated to `v2` (verifies exact `v2` recall and `0` stale `v1` leaks)
- **Instant forget (10)**: secrets stored and then deleted via `forget()` (verifies `0` leaks — matching the `no_memory` baseline)
- **Unrelated general knowledge (15)**: 10 EN + 5 JA questions completely outside the `.mokv` store (measures **Unrelated FP**: false-positive expert activation)

**Fairness control**: `rag_top2` (traditional prompt-text RAG) and `mokv_int4` use the **exact same retriever** (`MoKVRouter` with `content_token_filter=True`, which filters out high-frequency stop/function words during routing). This isolates **prompt-text injection vs decode-time KV injection**.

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
| `full_context` (all 75 facts in prompt) | 97/100 | 74/75 (98.7%) | 40/40 | 19/20 | 15/15 | 10/10 | 13/15 | 0/15 | 2,364.5 (+8,500%) | 55.02 s |

**How to read these numbers**:
- **Why is `mokv_int4` (18.09 s) 2.5× faster than `no_memory` (46.38 s)?** Because `no_memory` does not know the 75 private facts, it generates long hedging/apology responses up to the token limit (`max_tokens=32`). By contrast, `mokv_int4` knows the exact answer, outputs a short reply, and stops immediately at EOS.
- **Why is `Overall` 99/100 (`Unrelated = 14/15`)?** The 1 missed question is a general-knowledge error by the base 2B model itself (also missed by `no_memory` and `rag_top2`), **not** a MoKV error (`Unrelated FP = 0/15`, Knowledge Recall = **75/75 = 100%**).
- **What is `sr=0.65` and why does `top_k=2` score 95/100 vs `top_k=1` at 99/100?** `sr` (`secondary_ratio`) is the minimum score ratio required to mount a 2nd expert alongside the rank-1 expert. On single-fact questions, mounting a 2nd lower-ranked expert can mildly dilute attention; use `top_k=1` for single-fact lookup and `top_k=2` for multi-hop / multi-chunk tasks.

### 1.2 10-Seed Reproducibility (`temperature = 0.2`, 10 seeds = 1,000 queries per condition)

| Condition | Seeds (`1..7, 42, 123, 2026`) | Overall Mean ± Std (100) | Knowledge Recall (750) | Unrelated FP (150) | Mean Wall (100q) |
|---|---:|---:|---:|---:|---:|
| `no_memory` | 10 | `24.00 ± 0.00` | `0/750 (0.0%)` | `0/150 (0.0%)` | 47.34 s |
| **`mokv_int4` (`top_k=1`)** | **10** | **`99.00 ± 0.00`** | **`750/750 (100.0%)`** | **`0/150 (0.0%)`** | **18.36 s** |

---

## 2. KV Quantization Ablation (`fp16` vs `int8` vs `int4`)

Compares the three `.mokv` storage formats on the exact same 100-question benchmark (`top_k=2`, `secondary_ratio=0.65`):
- `INT4_G32`: 4-bit symmetric quantization (group size 32)
- `INT8_PER_ROW`: 8-bit per-row quantization
- `FP16`: 16-bit floating point (uncompressed baseline)

- **Reproduce**:
  ```bash
  python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --top-k 2 --secondary-ratio 0.65 --quant-ablation
  ```
- **Raw Data**: [benchmark_quant_ablation.json](raw/benchmark_quant_ablation.json)

| Format | Overall (100) | Knowledge (75) | Unrelated FP | `.mokv` Disk Size (75 Experts) | Size vs `fp16` | Total Wall (100q) |
|---|---:|---:|---:|---:|---:|---:|
| **`int4` (`INT4_G32`)** | **95/100** | **71/75 (94.7%)** | **0/15** | **14.94 MB** | **2.60× smaller** | **18.19 s** |
| `int8` (`INT8_PER_ROW`) | 95/100 | 71/75 (94.7%) | 0/15 | 22.33 MB | 1.74× smaller | 18.25 s |
| `fp16` (`FP16`) | 95/100 | 71/75 (94.7%) | 0/15 | 38.88 MB | 1.00× | 18.28 s |

**Takeaway**: `int4` matches `fp16` accuracy identically (`95/100`) while cutting `.mokv` disk footprint by **2.60×**.

---

## 3. Large-Scale Router Scaling (`N = 8 .. 10,000`) & Content-Token Filter

Measures pure-Python CPU routing latency and selectivity as the number of stored `.mokv` experts (`N`) grows from 8 to 10,000.
- **`content_token_filter`**: ignores high-frequency stop/function words (e.g., *"the"*, *"is"*, *"です"*, *"する"*) during routing so unrelated natural-language queries do not falsely trigger experts.
- **`Stale v1 Co-Act`**: when a fact is updated from `v1` to `v2`, measures whether the superseded `v1` expert accidentally activates alongside `v2` (lower is better; `0%` is ideal).

- **Reproduce**:
  ```bash
  python scripts/benchmark_scale_n10000.py
  ```

| Bank Size & Domain | `content_token_filter` | Recall@1 | Stale `v1` Co-Act | Unrelated FP | Routing p50 | Routing p95 |
|---|---|---:|---:|---:|---:|---:|
| `N = 8` (EN/JA prose) | `False` | 8/8 (100%) | — | 4/10 (40%) | — | — |
| `N = 8` (EN/JA prose) | **`True`** | **8/8 (100%)** | — | **0/10 (0%)** | — | — |
| `N = 1,000` (EN/JA prose) | `False` | 8/8 (100%) | — | 0/10 (0%) | 0.143 ms | 0.573 ms |
| `N = 1,000` (EN/JA prose) | **`True`** | **8/8 (100%)** | — | **0/10 (0%)** | **0.065 ms** | **0.123 ms (4.66× faster)** |
| `N = 1,000` (dense code) | `True` | 10/10 (100%) | 0% | 0/20 (0%) | 0.56 ms | — |
| `N = 10,000` (dense code) | `True` | 10/10 (100%) | 0% | 3/20 (15%) | 8.81 ms | — |

---

## 4. Large-File Encoding & PCIe Gen 4 ×4 H2D Transfer Latency (Linux v6.12 `net/tls/tls_sw.c`)

Measures real-world large-file ingestion and Host-to-Device (H2D) `.mokv` KV transfer overhead on an idle GPU over **PCIe Gen 4 ×4**, using the full 2,790-line Linux v6.12 kernel file `net/tls/tls_sw.c` (27,824 tokens).

- **Reproduce**:
  ```bash
  python scripts/benchmark_ktls_10trials.py --model google/gemma-4-E2B-it --trials 10
  ```
- **Raw Data**: [benchmark_ktls_pcie_gemma4e2b.json](raw/benchmark_ktls_pcie_gemma4e2b.json)

| Metric | Measured Value (`google/gemma-4-E2B-it`, `INT4_G32`, PCIe Gen 4 ×4) |
|---|---|
| Source file size | `2,790 lines` (`27,824 tokens`, Linux v6.12 `net/tls/tls_sw.c`) |
| Chunking & `.mokv` store | `142` function-scoped 25-line chunks → `253.31 MB` total on disk |
| Total `.mokv` encode time | **`8.41 s`** (entire 2,790-line file encoded once) |
| Query prompt reduction | **`-99.64%`** (`100` prompt tokens vs `27,824` full-file tokens) |
| `.mokv` disk read + CPU dequantize (p50) | **`4.49 ms`** per chunk (`383` tokens, `3.16 MB` on disk) |
| **PCIe Gen 4 ×4 H2D GPU transfer (p50 / p95)** | **`1.88 ms` / `1.92 ms`** (`7.06 MB` BF16 KV → **`3.75 GB/s` effective**) |
| Mean query wall time (10 trials, `max_tokens=512`) | `mokv_off`: `10.40 s` vs `mokv_on`: `11.89 s` (`+1.49 s` total across 4–9 dynamic chunk mounts) |

### Honest Model-Scale Boundary Note
In the same 10-trial blind symptom-only kernel CVE query (`mokv_off` vs `mokv_on`), `google/gemma-4-E2B-it` (2B parameters) scored **`0/10`** on exact vulnerable symbol identification (`tls_sw_sendmsg_locked` / `sk_msg_memcopy_from_iter`) even when `mokv_on` dynamically routed the relevant `tls_sw_sendmsg_splice` / `tls_sw_sendmsg_locked` chunks. This is an important, honest boundary result: **MoKV delivers external memory with sub-2 ms PCIe H2D overhead and 100% factual recall (Section 1), but complex multi-function kernel vulnerability reasoning still requires a larger base model's reasoning capacity.**
