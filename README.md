# yoroxi-mokv — Unified Split-KV MoKV (Mixture of KV)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616974.svg)](https://doi.org/10.5281/zenodo.25616974)

> **Give your local LLM 1,000,000+ tokens of external memory on a single 16 GB GPU — `+0` prompt tokens, intact prefix caches, zero training, and instant `rm` forgetting.**

[日本語版 README (README.ja.md)](README.ja.md) | [Full Benchmark Report](benchmarks/RESULTS.md) | [CLI & Migration Guide](docs/cli_guide.md) | [Architecture](docs/architecture.md)

> **Which MoKV repo should I use?**
> - **Python library, CLI & OpenAI-compatible server** → **This repo (`yoroxi-mokv`)**
> - **Fast native GGUF (`llama.cpp`, zero patches)** → [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)
> - **Long 8K–32K+ document block prefill on small VRAM** → [`yoroxi-mokv-prefill`](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)
> - **Minimal Hybrid Linear+Full Attention (2-bit MoE) PoC** → [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)

---

## Why MoKV?

**Unified Split-KV MoKV** stores external knowledge as quantized, RoPE-aligned **`.mokv`** KV-cache experts on disk (`int4` / `k8v4` / `int8` / `fp16`). During inference, **prefill stays 100% untouched** (`+0` extra prompt tokens, prefix cache preserved), and **decode dynamically routes only the relevant `top_k` `.mokv` experts** into a small fixed KV reserve bank.

| Capability | RAG / Prompt Injection | LoRA / Fine-Tuning | **MoKV (Unified Split-KV)** |
|---|:---:|:---:|:---:|
| **Prompt Bloat** | Yes (grows with context) | No | **No (`+0` prompt tokens)** |
| **Prefix Cache Intact** | No (mutates prompt) | Yes | **Yes (100% immutable prefill)** |
| **Zero Training / Fine-Tuning** | Yes | No (GPU hours) | **Yes (zero training)** |
| **Zero External Embedder / Vector DB** | No (needs embedder + DB) | Yes | **Yes (self-contained `.mokv` files)** |
| **Zero Reversal Curse (`B → A`)** | Yes | No (needs augmentation) | **Yes (`30/30 = 100%` Reverse)** |
| **Exceeds Model Max Context (1M on 128K)** | Partial (prompt grows) | Yes | **Yes (`1,000,245` tok, `20/20`)**\* |
| **Instant Exact Unlearning** | Easy | Hard | **Instant (`rm <id>.mokv`)** |

*\*Targeted recall across a large library, not simultaneous full-corpus summarization.*

---

## Benchmark Summary (Single Idle RTX 5060 Ti 16 GB)

All runs use `yoroxi-mokv`'s built-in Python/PyTorch engine (`TransformersMoKVEngine`). Full tables, hardware specs, reproduction commands, and raw JSON outputs are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Benchmark | Model | Key Measured Result (`+0` Prompt Tokens) |
|---|---|---|
| **100-Q 4-Way × 10 Seeds** (`1,000` queries) | `google/gemma-4-E2B-it` (`int4`) | **`99.00 ± 0.00 / 100`** (`750/750` recall, `0/150` FP), faster than same-router RAG (`18.09 s` vs `20.13 s`) |
| **1,000,245-Token Corpus on 128K Model** | `google/gemma-4-E2B-it` (`int4`) | **`20/20 (100%)`** across all 10 depth deciles, `0/10` FP, `0.339 s`/q (`8.26 GB` disk, `425 s` one-time encode) |
| **Zero Reversal Curse (`A→B` & `B→A`)** | `google/gemma-4-E2B-it` (`int4`) | **`30/30 (100%)` Forward** and **`30/30 (100%)` Reverse** with zero fine-tuning |
| **Linux v6.12 `net/tls/` Agent Audit** (30 sessions) | `openai/gpt-oss-20b` (`k8v4`) | Vulnerable transmit-fn discovery **`30% → 80% (2.67×)`**; `-62%` compactions in folded mode (`0/30` garbled) |
| **Stanford SQuAD v1.1** (200 Q × 3 models, [`docs/evals/squad_v11.md`](docs/evals/squad_v11.md)) | `Gemma-4-E2B` / `Qwen3-0.6B` / `gpt-oss-20b` | Beats Dense RAG on Substring Acc for 2/3 models (`42.0%` vs `35.0%`; `74.5%` vs `71.5%`); Dense RAG leads on raw Token F1 across all 3 |
| **Quantization & Large-File H2D** | `int4` / `int8` / `fp16` | Zero-loss `int4` (`95/100`, `2.60×` smaller); `1.88 ms` p50 PCIe Gen 4 ×4 H2D transfer |

---

## Quick Start

### 1. Install

```bash
# Core library + CLI + zero-GPU mock server
pip install -e .

# With PyTorch + HuggingFace Transformers backend
pip install -e ".[torch]"
```

### 2. Try in 30 Seconds (Zero-GPU Mock Mode)

```bash
# Start standalone OpenAI-compatible server in mock mode
mokv serve --mock --store ./work/demo_store --port 8080

# In another terminal: remember a fact & query via standard OpenAI API
mokv remember --endpoint http://127.0.0.1:8080 --text "struct SessionConfig { uint16_t max_retries = 4; };" --source session.hpp
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-mokv-tiny","messages":[{"role":"user","content":"What is max_retries in SessionConfig?"}]}'
```

### 3. Run With a Real Model

```bash
# OpenAI-compatible HTTP server
mokv serve --model Qwen/Qwen3.5-0.8B --quant int4 --store ./work/qwen_store --port 8080

# Or direct-model coding REPL (no HTTP server needed)
mokv repl --model Qwen/Qwen3.5-0.8B --quant int4 --workspace ./my_project
```

*For all CLI subcommands (`inspect`, `forget`, `route-debug`), cross-model `export`/`import`, and native C++ `llama.cpp` usage, see [`docs/cli_guide.md`](docs/cli_guide.md).*

---

## When NOT to Use MoKV (Trade-Offs & Known Limitations)

Every architecture trades one cost for another. Based on our measurements, here are the workloads where MoKV performs **worse** than standard prefill or RAG:

1. **Single-use / throwaway documents**: One-time `.mokv` encoding has upfront compute and storage cost (e.g., `425 s` and `8.26 GB` on disk for 1M tokens on `gemma-4-E2B-it`). If a document is queried only once, standard prefill or RAG is faster end-to-end.
2. **Full-corpus dense summarization & broad synthesis**: MoKV mounts only `top_k` experts within a fixed KV cap (e.g., inside local sliding-window limits). It is built for **targeted recall** over large knowledge bases, *not* summarizing 1M tokens simultaneously in a single pass.
3. **Paraphrased or multi-hop queries with lexical-only routing**: KV injection itself stays lossless when the right experts are mounted, but a purely lexical router trails Dense Embedding RAG on paraphrased questions (e.g., SQuAD v1.1 Token F1 across all 3 models, and `-6.2%` Substring Acc on 500-Q C++ eval) and cannot resolve indirect 2-hop chains in a single lexical pass. Pairing MoKV with a stronger dense/hybrid retriever closes this gap.
4. **Short documents that already fit comfortably in prompt**: If a short spec or reference fits inside the context window with zero compactions, placing it directly in the prompt avoids KV-cap truncation and is simpler.
5. **Model portability & disk footprint**: `.mokv` binaries are strictly bound to their originating model (`model_identify`); switching models requires re-encoding from the UTF-8 sidecar (`mokv export` / `mokv import`), and quantized KV files are larger on disk than raw UTF-8 text.
6. **Frequent mid-decode expert switching in pure Python**: In this reference Python engine, mid-decode PyTorch cache rebuilds can make wall time slower than RAG on models with verbose outputs or frequent switches (for native C++ speed, see [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)).

**Rule of thumb**: Use MoKV for **repeatedly queried** external knowledge, large codebases, or long-running agents where `+0` prompt bloat, intact prefix caches, and instant `rm` unlearning matter.

---

## Documentation

- [CLI, REPL, Model Migration & C++ Guide](docs/cli_guide.md) / [日本語](docs/cli_guide.ja.md)
- [Benchmark Results & Raw Data](benchmarks/RESULTS.md) / [日本語](benchmarks/RESULTS.ja.md)
- [Stanford SQuAD v1.1 Third-Party Evaluation](docs/evals/squad_v11.md) / [日本語](docs/evals/squad_v11.ja.md)
- [Architecture & Routing Parameters](docs/architecture.md) · [`.mokv` Binary Format Spec](docs/mokv_format.md) · [Changelog](CHANGELOG.md)
- [Preprint on Zenodo (DOI: 10.5281/zenodo.25616974)](https://doi.org/10.5281/zenodo.25616974) / [LaTeX](paper/mokv_paper.tex) / [English MD](paper/mokv_paper.md) / [日本語 MD](paper/mokv_paper.ja.md)

## Citation

```bibtex
@misc{shibuya2026mokv,
  author       = {Shibuya, Isao and {yoroxi-lab}},
  title        = {{MoKV (Mixture of KV): Prefill-Immutable, Decode-Time Dynamic External KV-Cache Routing for Large Language Models}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.5.0},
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
