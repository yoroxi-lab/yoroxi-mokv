# Unified Split-KV MoKV Architecture

## 1. Core Principle

Standard RAG concatenates retrieved text into the prompt before prefill, which lengthens the prompt, invalidates prefix caches, and degrades long-context attention.

**Unified Split-KV MoKV** separates **working context (Prefill KV)** from **external memory (`.mokv` KV experts)**:

```
Prompt Tokens ──► [Unmodified Prefill] ──► Immutable Prompt KV Cache (Prefix-Cache Friendly)
                                                    │
                                                    ▼  (Decode Step t)
Rolling Window ──► [MoKV Router] ──► Select top_k `.mokv` Experts ──► RoPE Shift ──► Split-KV Attention
```

- **Prefill**: Never sees external memory. Prefix-cache hit rate is 100% preserved.
- **Decode**: At each step, the lightweight MoKV Router scores stored experts against the rolling token window (`W = 16`). Selected `.mokv` tensors are loaded (with in-memory LRU caching), position-aligned via exact orthogonal RoPE shift `R(p + offset) = R(offset) * R(p)`, and attended to alongside the immutable prompt KV.
- **VRAM Efficiency**: Only the active `top_k` experts (capped by `kv_capacity`, default `1024` tokens) occupy KV memory; inactive experts stay compressed (`int4`/`int8`/`fp16`) on disk.

---

## 2. Routing Stack & Default Parameters

All defaults are empirically calibrated to be **model-agnostic** (no per-model retraining required):

| Mechanism | Parameter | Default | Role |
|---|---|---:|---|
| Dynamic Z-Gate (Background-Only) | `z0` | Auto `clamp(0.50 + 0.60*sqrt(2*ln(N)), 1.35, 2.45)` | Scales abstention threshold cleanly with bank size `N` (excludes top-`k` from background `mu`/`sig` for `N >= 4`) |
| Step-0 Prompt Scan | `step0_gamma` | `0.995` | Flat-decay full-prompt scan at decode step 0 so early metadata anchors (`file_id_XXXX`) are never missed |
| Score Floors | `min_raw`, `min_margin` | `0.14`, `0.03` | Prevents false activations on unrelated turns (0% leakage) |
| Saturating Residual-Novelty Gate | `novelty_tau` | `0.35` | Suppresses self-echo when information is already present in the open prompt |
| Asymmetric Switch Hysteresis | `hyst_z`, `switch_margin`, `grace_steps` | `0.65`, `0.04`, `3` | Keeps active experts stable across generic-token dips during code generation |
| Routing MMR Gate | `mmr_overlap` | `0.60` | Blocks stale near-duplicate (`v1`) co-activation when `top_k >= 2` while allowing distinct cross-file composition |
| Chronological Tie-Breaker | `time_bonus` | `0.04` | Prefers newer facts/code when overwriting previous definitions |
| Write-Time Superseding | `supersede_jaccard` | `0.70` | Automatically removes superseded near-duplicate `.mokv` files on write |

---

## 3. Model Binding & Portability

KV-cache tensors are native to a model's attention geometry and weights. Each `.mokv` file embeds a 32-byte `model_identify` SHA-256 hash:

```
SHA-256("<model_family>|<weight_identity>|<layout_tag>|<quant_format>|<kv_layer_ids>")
```

- Loading a `.mokv` file from a different model is strictly rejected.
- Sidecar metadata (`.meta.json`) preserves the original UTF-8 text so `mokv export` / `mokv import` can cleanly migrate knowledge whenever you upgrade or switch models.
