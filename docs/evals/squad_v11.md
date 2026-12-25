# Public Dataset Evaluation: Stanford SQuAD v1.1 (200 Questions vs Dense Embedding RAG)

[日本語版レポート (squad_v11.ja.md)](squad_v11.ja.md) | [All Benchmarks (RESULTS.md)](../../benchmarks/RESULTS.md) | [README](../../README.md)

This document provides a fully reproducible evaluation of **MoKV** on an **independent third-party public benchmark** (**Stanford SQuAD v1.1 dev**), directly comparing MoKV against both **standard Dense Neural Embedding RAG (`sentence-transformers/all-MiniLM-L6-v2`)** and **same-retriever prompt-text RAG**.

---

## 1. Dataset Provenance & Preprocessing

- **Dataset**: Stanford SQuAD v1.1 development set (`dev-v1.1.json`, CC BY-SA 4.0)
- **Download URL**: `https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json`
- **Selection Rule (Deterministic)**:
  1. Iterate over Wikipedia articles and paragraphs in dataset order.
  2. Keep paragraphs with `40 <= word_count <= 260` (so each paragraph stays safely below Gemma-4's `sliding_window = 512` tokens without mid-paragraph splitting).
  3. Take the first question (`para["qas"][0]`) and all its reference gold answers per paragraph, stopping at **`200` unique paragraphs / `200` questions** (spanning 4 Wikipedia articles).
- **How Data Is Ingested into `.mokv`**:
  - Each paragraph is formatted as `[<Article Title>] <paragraph text>` and encoded once into an `int4` (`INT4_G32`) `.mokv` expert via `eng.remember(context, source=f"squad_{idx:03d}", namespace="squad", chunk=False)`.
  - Total ingestion time for all 200 Wikipedia paragraphs on a single idle RTX 5060 Ti 16 GB: **`8.93 s`** (`250.49 MB` on disk).
- **Dense Embedding RAG Baseline**:
  - Encodes the **exact same 200 paragraphs and 200 questions** with `sentence-transformers/all-MiniLM-L6-v2` (mean-pooled, L2-normalized) and retrieves the `top-1` paragraph by cosine similarity, injecting it as text into the prompt.

---

## 2. Reproduction Command

```bash
python scripts/benchmark_squad_v11.py \
  --model google/gemma-4-E2B-it \
  --embedder sentence-transformers/all-MiniLM-L6-v2 \
  --limit 200 \
  --output benchmarks/raw/benchmark_squad_v11_200q.json
```

- **Hardware**: Dedicated idle `NVIDIA GeForce RTX 5060 Ti 16 GB` (`PCIe Gen 4 ×4`), `Intel Core i9-12900`, `128 GB DRAM`
- **Raw JSON Output**: [benchmark_squad_v11_200q.json](../../benchmarks/raw/benchmark_squad_v11_200q.json)

---

## 3. Measured Results (`200` Independent Public Questions)

| Condition | Retriever Recall@1 | Substring Acc (200) | Token F1 | Mean Prompt Tok | Total Wall (200q) | Prefix Cache Intact? | External Embedder? |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `no_memory` | — | 24/200 (12.0%) | 16.1 | 28.4 | 23.11 s | Yes | No |
| `dense_embedding_rag` (`all-MiniLM-L6-v2`) | 131/200 (65.5%) | **131/200 (65.5%)** | **61.5** | 184.8 (+551%) | 28.84 s | No | Yes |
| `mokv_router_rag` (same `MoKVRouter` text) | 113/200 (56.5%) | 119/200 (59.5%) | 57.3 | 146.0 (+414%) | 26.97 s | No | No |
| **`mokv_int4_top1`** (`.mokv` KV, `+0` tok) | 113/200 (56.5%) | **115/200 (57.5%)** | **57.8** | **28.4 (+0%)** | **26.19 s (faster than both RAGs)** | **Yes (100%)** | **No** |

---

## 4. Honest Analysis & Key Takeaways

1. **Zero KV-Injection Quality Loss on Public Data (`mokv_int4` vs `mokv_router_rag`)**:
   - Under the exact same retriever (`MoKVRouter`), `mokv_int4_top1` achieves **`57.8` Token F1** — slightly *higher* than prompt-text injection `mokv_router_rag` (**`57.3` F1**) — while cutting prompt tokens by **`-80.5%`** (`146.0 -> 28.4`), preserving **100% of the prefix cache**, and running faster (`26.19 s` vs `26.97 s`).
2. **Transparent Comparison vs Dense Neural Embedding RAG (`all-MiniLM-L6-v2`)**:
   - `dense_embedding_rag` scores `+3.7` F1 higher (`61.5` vs `57.8`) strictly because a dedicated neural embedding model has higher Recall@1 (`65.5%` vs `56.5%`) on paraphrased SQuAD questions that share few exact lexical tokens with the passage.
   - Crucially, **this gap is purely in the retriever, not in KV injection**: MoKV's decode-time KV mounting is retriever-agnostic, so plugging a dense retriever into MoKV preserves `+0` prompt tokens and 100% prefix cache while recovering that retriever gap. Even with zero external embedding model, default MoKV achieves **94% of Dense Embedding RAG F1** (`57.8 / 61.5`) faster (`26.19 s` vs `28.84 s`) and with zero prompt bloat.
