"""Unified Split-KV MoKV (Mixture of KV) reference implementation."""

from .chunker import BlockChunk, ChunkConfig, chunk_text, strip_chat_wrappers
from .format import (
    MAGIC,
    VERSION,
    MemoryLayerKV,
    MemorySnapshot,
    QuantFormat,
    compute_model_identify,
    deserialize_mokv,
    inspect_mokv_file,
    parse_quant_format,
    quantize_kv_tensor,
    dequantize_kv_tensor,
    serialize_mokv,
    shift_rope_keys,
)
from .router import (
    MoKVRouter,
    MoKVRouterConfig,
    RouteCandidate,
    RouteDecision,
    RouterDecodeState,
)
from .store import MemoryMetadata, ShardedMoKVStore, SupersededRecord

__all__ = [
    "MAGIC",
    "VERSION",
    "QuantFormat",
    "MemoryLayerKV",
    "MemorySnapshot",
    "MemoryMetadata",
    "SupersededRecord",
    "ShardedMoKVStore",
    "MoKVRouterConfig",
    "MoKVRouter",
    "RouteCandidate",
    "RouteDecision",
    "RouterDecodeState",
    "ChunkConfig",
    "BlockChunk",
    "chunk_text",
    "strip_chat_wrappers",
    "compute_model_identify",
    "parse_quant_format",
    "quantize_kv_tensor",
    "dequantize_kv_tensor",
    "serialize_mokv",
    "deserialize_mokv",
    "inspect_mokv_file",
    "shift_rope_keys",
]

__version__ = "0.5.0"
