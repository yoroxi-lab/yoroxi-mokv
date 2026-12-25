"""Binary .mokv (YRNKV002 v2) format reader/writer and KV quantization helpers."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

MAGIC = b"YRNKV002"
VERSION = 2
HEADER_SIZE = 64


class QuantFormat(IntEnum):
    """Quantization format for on-disk `.mokv` KV payloads."""

    FP16 = 1
    INT8_PER_ROW = 2
    INT4_G32 = 3
    K8V4 = 4

    @property
    def short_name(self) -> str:
        if self is QuantFormat.FP16:
            return "fp16"
        if self is QuantFormat.INT8_PER_ROW:
            return "int8"
        if self is QuantFormat.INT4_G32:
            return "int4"
        if self is QuantFormat.K8V4:
            return "k8v4"
        return "unknown"

    @property
    def k_format(self) -> "QuantFormat":
        return QuantFormat.INT8_PER_ROW if self is QuantFormat.K8V4 else self

    @property
    def v_format(self) -> "QuantFormat":
        return QuantFormat.INT4_G32 if self is QuantFormat.K8V4 else self


def parse_quant_format(name: str) -> QuantFormat:
    """Parse a human-readable quantization format string."""
    s = name.strip().lower()
    if s in ("fp16", "f16"):
        return QuantFormat.FP16
    if s in ("int8", "q8", "int8_per_row"):
        return QuantFormat.INT8_PER_ROW
    if s in ("int4", "q4", "int4_g32"):
        return QuantFormat.INT4_G32
    if s in ("k8v4", "k8_v4"):
        return QuantFormat.K8V4
    raise ValueError(f"Unsupported quantization format: {name!r}")


def compute_model_identify(
    model_family: str,
    weight_identity: str,
    layout_tag: str,
    kv_layer_ids: Sequence[int],
    quant_format: QuantFormat,
) -> str:
    """Compute the 64-hex-char SHA-256 namespace binding model, layout, and quant."""
    layers_str = ",".join(str(int(i)) for i in kv_layer_ids)
    payload = (
        f"{model_family}|{weight_identity}|{layout_tag}|"
        f"{quant_format.short_name}|{layers_str}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"key_matrix must be 2D, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-6, norms, 1.0)
    out = np.where(norms > 1e-6, arr / safe_norms, 0.0)
    return out.astype(np.float32, copy=False)


def quantize_kv_tensor(arr_f32: np.ndarray, fmt: QuantFormat) -> bytes:
    """Quantize a contiguous [n_heads, seq_len, head_dim] float32 KV tensor."""
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [n_heads, seq_len, head_dim], got {arr.shape}")
    n_heads, seq_len, head_dim = arr.shape
    total = n_heads * seq_len * head_dim

    if fmt is QuantFormat.FP16:
        return arr.astype("<f2").tobytes()
    if total == 0:
        return b""

    if fmt is QuantFormat.INT8_PER_ROW:
        rows = arr.reshape(n_heads * seq_len, head_dim)
        amax = np.max(np.abs(rows), axis=1)
        scales_f16 = np.maximum(amax / 127.0, 1e-8).astype("<f2")
        scales_q = scales_f16.astype(np.float32)
        inv = np.where(scales_q > 1e-12, 1.0 / scales_q, 0.0)[:, None]
        quants = np.clip(np.rint(rows * inv), -127, 127).astype(np.int8)
        return scales_f16.tobytes() + quants.tobytes()

    if fmt is QuantFormat.INT4_G32:
        if head_dim % 32 != 0:
            raise ValueError(f"INT4_G32 requires head_dim % 32 == 0, got {head_dim}")
        n_groups = total // 32
        groups = arr.reshape(n_groups, 32)
        amax = np.max(np.abs(groups), axis=1)
        scales_f16 = np.maximum(amax / 7.0, 1e-8).astype("<f2")
        scales_q = scales_f16.astype(np.float32)
        inv = np.where(scales_q > 1e-12, 1.0 / scales_q, 0.0)[:, None]
        q = np.clip(np.rint(groups * inv), -7, 7).astype(np.int32) + 8
        lo = q[:, 0::2] & 0xF
        hi = (q[:, 1::2] & 0xF) << 4
        packed = (lo | hi).astype(np.uint8)
        return scales_f16.tobytes() + packed.tobytes()

    raise ValueError(f"Unsupported QuantFormat: {fmt!r}")


def dequantize_kv_tensor(
    buf: bytes | memoryview,
    offset: int,
    n_heads: int,
    seq_len: int,
    head_dim: int,
    fmt: QuantFormat,
) -> tuple[np.ndarray, int]:
    """Dequantize a [n_heads, seq_len, head_dim] KV tensor starting at `offset`."""
    mv = memoryview(buf)
    total = n_heads * seq_len * head_dim

    if fmt is QuantFormat.FP16:
        byte_len = total * 2
        if offset + byte_len > len(mv):
            raise ValueError("Truncated FP16 KV payload")
        arr = np.frombuffer(mv[offset : offset + byte_len], dtype="<f2").astype(
            np.float32
        )
        return arr.reshape(n_heads, seq_len, head_dim).copy(), offset + byte_len

    if fmt is QuantFormat.INT8_PER_ROW:
        n_rows = n_heads * seq_len
        scales_bytes = n_rows * 2
        q_bytes = total
        if offset + scales_bytes + q_bytes > len(mv):
            raise ValueError("Truncated INT8_PER_ROW KV payload")
        scales = np.frombuffer(
            mv[offset : offset + scales_bytes], dtype="<f2"
        ).astype(np.float32)
        offset += scales_bytes
        quants = np.frombuffer(mv[offset : offset + q_bytes], dtype=np.int8).astype(
            np.float32
        )
        offset += q_bytes
        out = quants.reshape(n_rows, head_dim) * scales[:, None]
        return out.reshape(n_heads, seq_len, head_dim).copy(), offset

    if fmt is QuantFormat.INT4_G32:
        if head_dim % 32 != 0:
            raise ValueError(f"INT4_G32 requires head_dim % 32 == 0, got {head_dim}")
        n_groups = total // 32
        scales_bytes = n_groups * 2
        packed_bytes = total // 2
        if offset + scales_bytes + packed_bytes > len(mv):
            raise ValueError("Truncated INT4_G32 KV payload")
        scales = np.frombuffer(
            mv[offset : offset + scales_bytes], dtype="<f2"
        ).astype(np.float32)
        offset += scales_bytes
        packed = np.frombuffer(
            mv[offset : offset + packed_bytes], dtype=np.uint8
        ).reshape(n_groups, 16)
        offset += packed_bytes
        lo = (packed & 0x0F).astype(np.int32) - 8
        hi = ((packed >> 4) & 0x0F).astype(np.int32) - 8
        unpacked = np.empty((n_groups, 32), dtype=np.float32)
        unpacked[:, 0::2] = lo
        unpacked[:, 1::2] = hi
        out = unpacked * scales[:, None]
        return out.reshape(n_heads, seq_len, head_dim).copy(), offset

    raise ValueError(f"Unsupported QuantFormat: {fmt!r}")


def _quantized_tensor_byte_size(
    n_heads: int, seq_len: int, head_dim: int, fmt: QuantFormat
) -> int:
    total = n_heads * seq_len * head_dim
    if fmt is QuantFormat.FP16:
        return total * 2
    if fmt is QuantFormat.INT8_PER_ROW:
        return n_heads * seq_len * 2 + total
    if fmt is QuantFormat.INT4_G32:
        return (total // 32) * 2 + (total // 2)
    raise ValueError(f"Unsupported QuantFormat: {fmt!r}")


@dataclass
class MemoryLayerKV:
    """Per-layer post-RoPE (positions 0..seq_len-1) K and V tensors in float32."""

    layer_id: int
    k: np.ndarray  # [n_heads, seq_len, head_dim] float32
    v: np.ndarray  # [n_heads, seq_len, head_dim] float32

    @property
    def n_heads(self) -> int:
        return int(self.k.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.k.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.k.shape[2])


@dataclass
class MemorySnapshot:
    """Deserialized `.mokv` memory snapshot."""

    model_identify: str  # 64-hex-char SHA-256
    quant_format: QuantFormat = QuantFormat.INT4_G32
    seq_len: int = 0
    key_matrix: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float32)
    )
    kv_layers: list[MemoryLayerKV] = field(default_factory=list)

    @property
    def n_key_tokens(self) -> int:
        return int(self.key_matrix.shape[0]) if self.key_matrix.ndim == 2 else 0

    @property
    def addr_dim(self) -> int:
        return int(self.key_matrix.shape[1]) if self.key_matrix.ndim == 2 else 0


def serialize_mokv(snapshot: MemorySnapshot) -> bytes:
    """Serialize a MemorySnapshot into `.mokv` (YRNKV002 v2) binary bytes."""
    model_id_bytes = bytes.fromhex(snapshot.model_identify)
    if len(model_id_bytes) != 32:
        raise ValueError("model_identify must be a 64-hex-char SHA-256 string")

    norm_keys = _l2_normalize_rows(snapshot.key_matrix)
    n_key_tokens, addr_dim = norm_keys.shape

    parts: list[bytes] = [
        MAGIC,
        model_id_bytes,
        struct.pack(
            "<6I",
            VERSION,
            int(snapshot.quant_format),
            len(snapshot.kv_layers),
            int(snapshot.seq_len),
            int(n_key_tokens),
            int(addr_dim),
        ),
        norm_keys.astype("<f2").tobytes(),
    ]

    for layer in snapshot.kv_layers:
        if layer.k.shape != layer.v.shape:
            raise ValueError(
                f"Layer {layer.layer_id} K/V shape mismatch: {layer.k.shape} vs {layer.v.shape}"
            )
        n_heads, seq_len, head_dim = layer.k.shape
        parts.append(
            struct.pack("<4I", int(layer.layer_id), n_heads, seq_len, head_dim)
        )
        parts.append(quantize_kv_tensor(layer.k, snapshot.quant_format.k_format))
        parts.append(quantize_kv_tensor(layer.v, snapshot.quant_format.v_format))

    return b"".join(parts)


def deserialize_mokv(
    data: bytes | memoryview, expected_model_identify: str | None = None
) -> MemorySnapshot:
    """Deserialize `.mokv` binary bytes into a MemorySnapshot."""
    mv = memoryview(data)
    if len(mv) < HEADER_SIZE:
        raise ValueError(f".mokv payload too small: {len(mv)} < {HEADER_SIZE}")
    if bytes(mv[:8]) != MAGIC:
        raise ValueError(f"Bad .mokv magic: {bytes(mv[:8])!r}")

    model_id_hex = bytes(mv[8:40]).hex()
    if (
        expected_model_identify is not None
        and model_id_hex.lower() != expected_model_identify.lower()
    ):
        raise ValueError(
            f"model_identify mismatch: file={model_id_hex}, expected={expected_model_identify}"
        )

    ver, dtype_id, n_layers, seq_len, m_k, d_a = struct.unpack_from("<6I", mv, 40)
    if ver != VERSION:
        raise ValueError(f"Unsupported .mokv version: {ver} (expected {VERSION})")
    quant_format = QuantFormat(dtype_id)

    offset = HEADER_SIZE
    key_bytes = m_k * d_a * 2
    if offset + key_bytes > len(mv):
        raise ValueError("Truncated key_matrix in .mokv")
    key_matrix = (
        np.frombuffer(mv[offset : offset + key_bytes], dtype="<f2")
        .astype(np.float32)
        .reshape(m_k, d_a)
        .copy()
    )
    offset += key_bytes

    kv_layers: list[MemoryLayerKV] = []
    for _ in range(n_layers):
        if offset + 16 > len(mv):
            raise ValueError("Truncated layer header in .mokv")
        layer_id, n_heads, l_seq, head_dim = struct.unpack_from("<4I", mv, offset)
        offset += 16
        k, offset = dequantize_kv_tensor(
            mv, offset, n_heads, l_seq, head_dim, quant_format.k_format
        )
        v, offset = dequantize_kv_tensor(
            mv, offset, n_heads, l_seq, head_dim, quant_format.v_format
        )
        kv_layers.append(MemoryLayerKV(layer_id=layer_id, k=k, v=v))

    return MemorySnapshot(
        model_identify=model_id_hex,
        quant_format=quant_format,
        seq_len=seq_len,
        key_matrix=key_matrix,
        kv_layers=kv_layers,
    )


def inspect_mokv_file(path: str | Path) -> dict:
    """Fast header & layer-table inspection of a `.mokv` file without dequantizing."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"File too small ({len(raw)} bytes): {p}")
    if raw[:8] != MAGIC:
        raise ValueError(f"Invalid .mokv magic {raw[:8]!r} in {p}")

    model_id_hex = raw[8:40].hex()
    ver, dtype_id, n_layers, seq_len, m_k, d_a = struct.unpack_from("<6I", raw, 40)
    if ver != VERSION:
        raise ValueError(f"Unsupported .mokv version: {ver} (expected {VERSION})")
    quant_format = QuantFormat(dtype_id)

    offset = HEADER_SIZE + m_k * d_a * 2
    if offset > len(raw):
        raise ValueError(f"Truncated key_matrix in {p}")
    layers = []
    for _ in range(n_layers):
        if offset + 16 > len(raw):
            raise ValueError(f"Truncated layer header in {p}")
        layer_id, n_heads, l_seq, head_dim = struct.unpack_from("<4I", raw, offset)
        offset += 16
        k_fmt = quant_format.k_format
        v_fmt = quant_format.v_format
        if (k_fmt is QuantFormat.INT4_G32 or v_fmt is QuantFormat.INT4_G32) and (head_dim % 32) != 0:
            raise ValueError(f"INT4_G32 requires head_dim % 32 == 0, got {head_dim}")
        k_bytes = _quantized_tensor_byte_size(n_heads, l_seq, head_dim, k_fmt)
        v_bytes = _quantized_tensor_byte_size(n_heads, l_seq, head_dim, v_fmt)
        offset += k_bytes + v_bytes
        if offset > len(raw):
            raise ValueError(f"Truncated KV payload for layer {layer_id} in {p}")
        layers.append(
            {
                "layer_id": layer_id,
                "n_heads": n_heads,
                "seq_len": l_seq,
                "head_dim": head_dim,
            }
        )

    return {
        "path": str(p),
        "file_bytes": len(raw),
        "magic": MAGIC.decode("ascii"),
        "version": ver,
        "model_identify": model_id_hex,
        "quant_format": quant_format.short_name,
        "n_layers": n_layers,
        "seq_len": seq_len,
        "n_key_tokens": m_k,
        "addr_dim": d_a,
        "layers": layers,
    }


def shift_rope_keys(
    k_f32: np.ndarray,
    position_offset: int,
    inv_freq: np.ndarray | Iterable[float],
) -> np.ndarray:
    """Apply exact orthogonal RoPE position shift R(p + offset) = R(offset) * R(p).

    Supports both full RoPE (2 * len(inv_freq) == head_dim) and partial RoPE
    (2 * len(inv_freq) < head_dim), using standard half-split pairing (x0, x1).
    """
    arr = np.array(k_f32, dtype=np.float32, copy=True)
    if position_offset == 0:
        return arr
    inv = np.asarray(list(inv_freq), dtype=np.float64)
    if inv.size == 0:
        return arr
    half = inv.size
    head_dim = arr.shape[-1]
    if half * 2 > head_dim:
        raise ValueError(f"inv_freq length {half} exceeds head_dim/2 ({head_dim // 2})")

    angles = float(position_offset) * inv
    cos_v = np.cos(angles).astype(np.float32)
    sin_v = np.sin(angles).astype(np.float32)

    x0 = arr[..., :half].copy()
    x1 = arr[..., half : 2 * half].copy()
    arr[..., :half] = x0 * cos_v - x1 * sin_v
    arr[..., half : 2 * half] = x1 * cos_v + x0 * sin_v
    return arr
