# `.mokv` Binary Format Specification (`YRNKV002` v2)

All multi-byte integers and IEEE-754 half-precision floats (`fp16`) are **little-endian**.

## 1. File Header (64 bytes)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 8 | `char[8]` | `magic` | ASCII `"YRNKV002"` |
| 8 | 32 | `uint8[32]` | `model_identify` | SHA-256 binding model family, weights, layout, quant, and KV layer IDs |
| 40 | 4 | `uint32` | `version` | Format version (`2`) |
| 44 | 4 | `uint32` | `quant_format` | `1 = FP16`, `2 = INT8_PER_ROW`, `3 = INT4_G32`, `4 = K8V4` (`K=INT8_PER_ROW`, `V=INT4_G32`) |
| 48 | 4 | `uint32` | `n_layers` | Number of stored KV attention layers (non-KV layers omitted) |
| 52 | 4 | `uint32` | `seq_len` | Number of tokens in this memory expert |
| 56 | 4 | `uint32` | `n_key_tokens` | Number of rows (`m_k`) in the addressing key matrix |
| 60 | 4 | `uint32` | `addr_dim` | Embedding dimension (`d_a`) of each addressing key row |

## 2. Addressing Key Matrix

Immediately follows the header at offset `64`:
- `n_key_tokens * addr_dim` IEEE-754 `fp16` values (`n_key_tokens * addr_dim * 2` bytes).
- Each row is L2-normalized prior to `fp16` conversion.

## 3. Per-Layer KV Payloads (`n_layers` records)

Each layer record consists of:
1. **Layer Header (16 bytes)**: `layer_id (u32)`, `n_heads (u32)`, `seq_len (u32)`, `head_dim (u32)`.
2. **Quantized `K` Tensor** of shape `[n_heads, seq_len, head_dim]`.
3. **Quantized `V` Tensor** of shape `[n_heads, seq_len, head_dim]`.

### Quantization Layouts (`total = n_heads * seq_len * head_dim`)

- **`FP16` (`1`)**: `total * 2` bytes of raw little-endian `fp16`.
- **`INT8_PER_ROW` (`2`)**:
  - `n_heads * seq_len` `fp16` scales (`max(amax / 127.0, 1e-8)` per row).
  - `total` signed `int8` values (`clamp(round(x / scale), -127, 127)`).
- **`INT4_G32` (`3`)** (requires `head_dim % 32 == 0`):
  - `total / 32` `fp16` scales (`max(amax / 7.0, 1e-8)` per 32-element group).
  - `total / 2` packed `uint8` bytes: `lo = (q0 + 8) & 0xF`, `hi = ((q1 + 8) & 0xF) << 4`, `q in [-7, 7]`.
- **`K8V4` (`4`)** (mixed precision, requires `head_dim % 32 == 0`):
  - **`K` tensor** encoded as `INT8_PER_ROW` (`2`) to preserve `Q·K^T` softmax precision.
  - **`V` tensor** encoded as `INT4_G32` (`3`) for compact storage.

## 4. Sharded Directory Layout

```
<store_root>/<model_identify_hex>/<mem_id[0:2]>/<mem_id[2:4]>/<mem_id>.mokv
<store_root>/<model_identify_hex>/<mem_id[0:2]>/<mem_id[2:4]>/<mem_id>.meta.json  (optional sidecar)
```
