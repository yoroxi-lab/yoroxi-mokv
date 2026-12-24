#!/usr/bin/env python3
"""Verify `.mokv` (YRNKV002 v2) binary round-trip across FP16, INT8, and INT4_G32."""

from __future__ import annotations

import numpy as np

from mokv.format import (
    MemoryLayerKV,
    MemorySnapshot,
    QuantFormat,
    compute_model_identify,
    deserialize_mokv,
    serialize_mokv,
    shift_rope_keys,
)


def main() -> None:
    rng = np.random.default_rng(42)
    n_heads, seq_len, head_dim, addr_dim = 4, 16, 64, 32
    k0 = rng.standard_normal((n_heads, seq_len, head_dim)).astype(np.float32) * 0.5
    v0 = rng.standard_normal((n_heads, seq_len, head_dim)).astype(np.float32) * 0.5
    km = rng.standard_normal((seq_len, addr_dim)).astype(np.float32)

    for fmt, max_mae in (
        (QuantFormat.FP16, 1e-3),
        (QuantFormat.INT8_PER_ROW, 2e-2),
        (QuantFormat.INT4_G32, 1.5e-1),
    ):
        mid = compute_model_identify("test", "weights", "h4_d64", [0, 1], fmt)
        snap = MemorySnapshot(
            model_identify=mid,
            quant_format=fmt,
            seq_len=seq_len,
            key_matrix=km,
            kv_layers=[
                MemoryLayerKV(layer_id=0, k=k0, v=v0),
                MemoryLayerKV(layer_id=1, k=k0 * 0.5, v=v0 * 0.5),
            ],
        )
        raw = serialize_mokv(snap)
        dec = deserialize_mokv(raw, expected_model_identify=mid)
        mae_k = float(np.mean(np.abs(dec.kv_layers[0].k - k0)))
        mae_v = float(np.mean(np.abs(dec.kv_layers[0].v - v0)))
        assert mae_k < max_mae and mae_v < max_mae, (fmt, mae_k, mae_v)
        print(
            f"[PASS] {fmt.short_name:4s}: bytes={len(raw):6d}  "
            f"mae_k={mae_k:.5f}  mae_v={mae_v:.5f}"
        )

    # Verify orthogonal RoPE shift additivity: shift(+7) then shift(-7) == identity
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2) / float(head_dim)))
    k_shifted = shift_rope_keys(k0, +7, inv_freq)
    k_back = shift_rope_keys(k_shifted, -7, inv_freq)
    err = float(np.max(np.abs(k_back - k0)))
    assert err < 1e-5, f"RoPE round-trip error too large: {err}"
    print(f"[PASS] RoPE shift (+7 then -7) max_abs_err={err:.2e}")


if __name__ == "__main__":
    main()
