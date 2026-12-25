# MoKV Benchmark Results & Reproducibility Report

[日本語版レポートはこちら (RESULTS.ja.md)](RESULTS.ja.md) | [README](../README.md) | [Paper](../paper/mokv_paper.md)

## What is MoKV? (30-Second Overview)

**MoKV (Mixture of KV)** gives an LLM external knowledge **without adding text to the prompt, without invalidating the prefix cache, and without fine-tuning**:

1. Knowledge (facts, documents, source code) is pre-encoded once into compact, quantized Key-Value cache files on disk (**`.mokv` experts**).
2. At inference time, **prefill (prompt processing) stays 100% unchanged** (`+0` prompt tokens).
3. During **decode (token generation)**, a lightweight router dynamically selects the most relevant `top_k` `.mokv` experts (typically 1–2) and attaches their KV tensors directly into Attention. Deleting a `.mokv` file erases that knowledge immediately.

All benchmarks below were run exclusively on **`yoroxi-mokv`'s built-in Python/PyTorch engine (`TransformersMoKVEngine`)** on a **dedicated, completely idle consumer GPU** (0 background GPU processes, no external inference servers) so that every number can be independently reproduced from this repository.

### Quick Navigation
1. [100-Question 4-Way Comparison & 10-Seed Reproducibility (1,000 Queries)](#1-100-question-4-way-comparison--10-seed-reproducibility-1000-queries)
2. [KV Quantization Ablation (`fp16` vs `int8` vs `int4`)](#2-kv-quantization-ablation-fp16-vs-int8-vs-int4)
3. [Large-Scale Router Scaling (`N = 8 .. 10,000`) & Content-Token Filter](#3-large-scale-router-scaling-n--8--10000--content-token-filter)
4. [Large-File Encoding & PCIe Gen 4 ×4 H2D Transfer Latency](#4-large-file-encoding--pcie-gen-4-4-h2d-transfer-latency-linux-v612-nettlstls_swc)
5. [Autonomous Multi-File Agent Audit — Linux v6.12 `net/tls/` (3-Way, 30 Sessions)](#5-autonomous-multi-file-agent-audit--linux-v612-nettls-3-way-ablation-10-seeds--30-sessions)
6. [1,000,000-Token Corpus on a 128K-Context Model (Single 16 GB GPU)](#6-1000000-token-corpus-on-a-128k-context-model-single-16-gb-consumer-gpu)
7. [Reversal Curse Avoidance (`A -> B` vs `B -> A`, 30 Bilingual Facts)](#7-reversal-curse-avoidance-a---b-vs-b---a-30-bilingual-facts)
8. [Third-Party Public Dataset: Stanford SQuAD v1.1 (200 Q vs Dense Embedding RAG)](#8-third-party-public-dataset-stanford-squad-v11-200-q-vs-dense-embedding-rag)

---

## Test Hardware & Execution Environment

| Item | Specification |
|---|---|
| **GPU & VRAM** | NVIDIA GeForce RTX 5060 Ti (**16 GB VRAM**, dedicated idle GPU: 0 other processes) |
| **PCIe Link** | **PCIe Gen 4 ×4** (theoretical unidirectional ~7.8 GB/s; directly relevant to Host-to-Device `.mokv` KV transfers) |
| **CPU** | Intel Core i9-12900 (12th Gen) |
| **System DRAM** | 128 GB (123 GiB usable) |
| **Inference Engine** | `yoroxi-mokv` built-in `TransformersMoKVEngine` (PyTorch + HuggingFace Transformers, no external server) |
| **Models** | `google/gemma-4-E2B-it` (`bfloat16` weights); `openai/gpt-oss-20b` (native `MXFP4` 4-bit weights, `13.78 GB` VRAM) |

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

**Takeaway**: `int4` matches `fp16` accuracy identically (`95/100`) while cutting `.mokv` disk footprint by **2.60×**. *(Note: A preliminary simulated quantization probe — fake-quantized in-memory, not yet serialized in the `.mokv` binary format — at `top_k=1` on the same 100-Q suite further indicates **zero accuracy loss** down to **2-bit asymmetric group-32 KV (`int2`)**: `fp16` = `k8v4` = `int4` = `int3` = `k4v2` = `k3v2` = `int2` at **`99/100`** / **`75/75`**, corresponding to **`5.33×`** theoretical raw KV compression vs `fp16`. Shipped `.mokv` binary formats are currently `fp16`, `int8`, `int4`, and `k8v4`.)*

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
In the same 10-trial blind symptom-only kernel CVE query (`mokv_off` vs `mokv_on`), `google/gemma-4-E2B-it` (2B parameters) scored **`0/10`** on exact vulnerable symbol identification (`tls_sw_sendmsg_locked` / `sk_msg_memcopy_from_iter`) even when `mokv_on` dynamically routed the relevant `tls_sw_sendmsg_splice` / `tls_sw_sendmsg_locked` chunks. This is an important, honest boundary result: **MoKV delivers external memory with sub-2 ms PCIe H2D overhead and 100% factual recall (Section 1), but complex multi-function kernel vulnerability reasoning requires a larger base model (tested next in Section 5 with `openai/gpt-oss-20b`).**

---

## 5. Autonomous Multi-File Agent Audit — Linux v6.12 `net/tls/` (3-Way Ablation, 10 Seeds = 30 Sessions)

Tests a realistic coding agent (`ls` / `grep` / `read`, up to 10 steps) autonomously auditing the **entire Linux v6.12 `net/tls/` directory** (**12 files, 7,359 lines**) for the `msg_plaintext` / `sg.curr` wrap-around vulnerability (CVE-2026-145930; no CVE ID given in `USER_TASK`. *Transparency note*: in the recorded JSON run, the illustrative `SYSTEM_PROMPT` tool-format example included `read` on `tls_sw.c`, applied identically across all 3 conditions — hence `tls_sw.c Found = 10/10` for all 3; the primary metric is identifying the exact vulnerable C functions after compaction, and the script's tool example has since been replaced with generic `example.c`.) under a strict **2,048-token context budget** with automatic compaction on an idle 16 GB consumer GPU.

- **Model & KV Format**: `openai/gpt-oss-20b` (native `MXFP4`, `13.78 GB` VRAM) + `.mokv` **`k8v4`** (`K = INT8_PER_ROW`, `V = INT4_G32`) on `full_attention` layers with sliding-window RoPE alignment.
- **3-Way Ablation Design** (cleanly separating MoKV memory rescue from prompt folding):
  1. **`mokv_off`** (Standard Agent): `read` puts raw code into context; auto-compaction summarizes older turns whenever prompt > 2,048 tokens.
  2. **`mokv_on_hybrid`** (Context + `.mokv k8v4` Backup): `read` puts raw code into context **and** saves chunks to `.mokv`; when auto-compaction evicts earlier files from the prompt, `.mokv` rescues them during decode.
  3. **`mokv_on_folded`** (Zero-Code-in-Context): `read` **never** puts raw source code into context — it encodes directly to `.mokv (k8v4)` and returns only a metadata stub (`file`, `lines`, `chunks`), forcing the agent to rely strictly on `.mokv` external KV memory.
- **Reproduce**:
  ```bash
  python scripts/benchmark_net_tls_agent.py \
    --model openai/gpt-oss-20b --quant k8v4 \
    --context-budget 2048 --max-steps 10 --seeds 1,2,3,4,5,6,7,8,9,10
  ```
- **Raw Data**: [benchmark_net_tls_3way_10seeds.json](raw/benchmark_net_tls_3way_10seeds.json)

| Condition (`10 seeds` each, `T = 0.2`) | Garbled Output | `tls_sw.c` Found | `tls_sw_sendmsg_locked` | `tls_sw_sendmsg_splice` | `sk_msg_memcopy_from_iter` | **Any Vulnerable Fn** | Mean Compactions | Mean `.mokv` Encode | Mean Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ① `mokv_off` (Context + 2K Compaction) | 0/10 | 10/10 | 2/10 (20%) | 2/10 (20%) | 0/10 (0%) | **3/10 (30%)** | 3.40 | 0.00 s | 36.25 s |
| **② `mokv_on_hybrid`** (Context + `.mokv k8v4`) | **0/10** | **10/10** | **6/10 (60%, 3.0×)** | **5/10 (50%, 2.5×)** | **1/10 (10%)** | **8/10 (80%, 2.67×)** | 3.50 | 6.61 s | 54.34 s |
| **③ `mokv_on_folded`** (`read` = `.mokv` Only) | **0/10** | **10/10** | **4/10 (40%, 2.0×)** | **6/10 (60%, 3.0×)** | 0/10 (0%) | **8/10 (80%, 2.67×)** | **1.30 (-62%)** | 6.74 s | 55.03 s |

**Key Takeaways**:
- **① vs ② (Compaction Rescue)**: Under identical 2K auto-compaction (~3.4–3.5 compactions/session), adding `.mokv (k8v4)` boosts vulnerable transmit-function identification from **30% → 80% (`2.67×`)** (`tls_sw_sendmsg_locked` **20% → 60%**, `3.0×`).
- **② vs ③ (Zero-Code-in-Context)**: Even when `read` puts **zero source code** into the prompt, `mokv_on_folded` matches the **80% (`8/10`)** vulnerable-function discovery rate while cutting auto-compactions by **-62%** (`3.40 → 1.30`).
- **Stability**: **0/30** garbled outputs across all 30 autonomous multi-turn sessions on a hybrid sliding-window (`window=128`) + full-attention 20B MoE model.
- **Why is `mokv_on` (~54–55 s) slower than `mokv_off` (~36 s) here?** Two measured factors: (1) one-time `.mokv` encoding of newly read C files (`~6.7 s`), and (2) mid-decode PyTorch cache rebuilds in the reference Python engine whenever experts switch (prioritizing readability over fused C++ KV-mount kernels).

---

## 6. 1,000,000-Token Corpus on a 128K-Context Model (Single 16 GB Consumer GPU)

Demonstrates targeted retrieval over a **1,000,245-token synthetic template-filled corpus** (`7.6×` larger than the model's hard `131,072`-token context limit; 3,000 unique multi-domain synthetic reports where the 20 needle proper nouns do not appear in filler) on a single `16 GB` consumer GPU (`google/gemma-4-E2B-it`, `INT4_G32`) with `+0` extra prompt tokens.

- **Corpus & Encoding**: `3,000` unique multi-domain technical reports (~333 tokens/chunk, kept `< sliding_window=512`), totaling **`1,000,245` tokens** → **`8.26 GB`** on disk (`int4`), encoded once in **`425.02 s`** (`2,353 tok/s`).
- **Sample Stored Document (Depth 0–10%)**:
  > `[Report DOC-00076 | Sector: Hydrology | Campaign: 2022-Q1]` ... `CRITICAL RECORD: Expedition Borealis-01 discovered crystalline compound Auralite-101.`
- **Sample Stored Document (Depth 80–90%, Japanese)**:
  > `重要記録：深海探査機カイコウ17号がマリアナ海溝で採取した新鉱物は「アビサライト17」である。`
- **Sample Questions & Measured Outputs**:
  - *"According to the archive, what did Expedition Borealis-01 find or measure?"* → `no_memory`: misses (`0/20`) | `mokv_int4`: **`Auralite-101`**
  - *"深海探査機カイコウ17号について、マリアナ海溝で採取した新鉱物は何ですか？"* → `no_memory`: misses (`0/20`) | `mokv_int4`: **`アビサライト17`**
- **Reproduce**:
  ```bash
  python scripts/benchmark_1m_tokens.py --model google/gemma-4-E2B-it
  ```
- **Raw Data**: [benchmark_1m_tokens_gemma4e2b.json](raw/benchmark_1m_tokens_gemma4e2b.json)

| Condition | Needle Recall (20, All 10 Deciles 0–100%) | Unrelated Acc (10) | Unrelated FP (10) | Mean Prompt Tok | Mean Query Wall |
|---|---:|---:|---:|---:|---:|
| `full_context` (1M tokens) | **IMPOSSIBLE** (`1M > 128K` max context & `> 16 GB` VRAM) | — | — | 1,000,245 | — |
| `no_memory` | 0/20 (0%) | 9/10 | 0/10 | 30.0 | 0.374 s |
| `rag_top1` (same router) | 20/20 (100%) | 9/10 | 0/10 | 268.9 (+796%) | 0.352 s |
| **`mokv_int4` (`top_k=1`)** | **20/20 (100%, 2/2 every decile)** | **9/10** | **0/10 (0%)** | **30.0 (+0%)** | **0.339 s (fastest)** |

*(Notes: The 1 missed unrelated question (`9/10`) is the base 2B model's own error, identical across `no_memory`, `rag_top1`, and `mokv_int4` with `Unrelated FP = 0/10`. MoKV dynamically routes `top_k` relevant chunks per query; this benchmark evaluates targeted recall and unrelated-query rejection across 1M tokens, not single-pass dense summarization of all 1M tokens simultaneously.)*

---

## 7. Reversal Curse Avoidance (`A -> B` vs `B -> A`, 30 Bilingual Facts)

Unlike weight-based Fine-Tuning / LoRA — which update autoregressive weights left-to-right and famously fail on reverse queries (*"A is B"* does not generalize to *"B is A"*) — MoKV stores the full sentence KV cache and routes symmetrically on any content token (`A` or `B`).

- **Model**: `google/gemma-4-E2B-it` (`INT4_G32`, `top_k=1`)
- **Stored Fact Example (Forward-Only, 1 sentence)**:
  - EN: `"Deep-sea probe Aurelia-9 discovered the rare mineral Veridite."`
  - JA: `"惑星探査機ミライ7号は未知の化合物「クリオフェリン」を検出した。"`
- **Queries Tested (Zero `"B is A"` data augmentation)**:
  - Forward: *"What rare mineral did deep-sea probe Aurelia-9 discover?"* → **`Veridite`**
  - Reverse: *"Which deep-sea probe discovered the rare mineral Veridite?"* → **`Aurelia-9`**
- **Reproduce**:
  ```bash
  python scripts/benchmark_reversal_curse.py --model google/gemma-4-E2B-it
  ```

| Condition | Forward (`A -> B`, 30 Qs) | Reverse (`B -> A`, 30 Qs) |
|---|---:|---:|
| `no_memory` | 0/30 (EN 0/20, JA 0/10) | 0/30 (EN 0/20, JA 0/10) |
| **`mokv_int4` (`top_k=1`)** | **30/30 (100%: EN 20/20, JA 10/10)** | **30/30 (100%: EN 20/20, JA 10/10)** |

---

## 8. Third-Party Public Dataset: Stanford SQuAD v1.1 (200 Q × 3 Model Families vs Dense Embedding RAG)

Dedicated reproducibility report (with exact commands, methodology, and verbatim I/O samples): **[docs/evals/squad_v11.md](../docs/evals/squad_v11.md)** ([日本語版](../docs/evals/squad_v11.ja.md)) | **Raw Data**: [Gemma-4-E2B](raw/benchmark_squad_v11_200q.json), [Qwen3-0.6B](raw/benchmark_squad_v11_200q_qwen3_0.6b.json), [gpt-oss-20b](raw/benchmark_squad_v11_200q_gpt_oss_20b.json)

| Model (Arch / KV) | `no_memory` | `dense_embedding_rag` (`all-MiniLM-L6-v2`) | `mokv_router_rag` (same router text) | **`mokv` (`.mokv` KV, `+0` tok, 100% Prefix Cache)** |
|---|---:|---:|---:|---:|
| **`google/gemma-4-E2B-it`** (2B Hybrid SW-512, `int4`) | `12.0%` (F1 `16.1`, `23.1s`) | **`65.5%`** (**F1 `61.5`**, `28.8s`) | `59.5%` (F1 `57.3`, `27.0s`) | `57.5%` (**F1 `57.8`**, **`26.2s` fastest**) |
| **`Qwen/Qwen3-0.6B`** (0.6B Dense GQA, `int4`, `--no-think`) | `2.5%` (F1 `4.5`, `53.0s`) | `35.0%` (**F1 `30.5`**, `35.8s`) | `33.0%` (F1 `28.0`, `39.7s`) | **`42.0%` (beats both RAGs!)** (F1 `26.1`, `54.2s`) |
| **`openai/gpt-oss-20b`** (20B MoE SW-128, `k8v4`) | `25.0%` (F1 `17.3`, `1019s`) | `71.5%` (**F1 `64.2`**, `759s`) | `66.5%` (F1 `60.5`, `784s`) | **`74.5%` (beats both RAGs!)** (F1 `56.5`, `871s`) |

*(Note: On `Qwen3-0.6B` and `gpt-oss-20b`, MoKV beats both RAG baselines in Substring Accuracy with `+0` prompt tokens and zero external embedder, while prompt-injected RAG's `"Reference passage:"` framing nudges shorter bare-span extraction that raises precision-heavy Token F1; full per-model breakdowns and verbatim I/O samples are in [docs/evals/squad_v11.md](../docs/evals/squad_v11.md).)*
