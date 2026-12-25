"""Unified Split-KV MoKV inference engines (Transformers + deterministic Mock)."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from .chunker import ChunkConfig, chunk_text
from .format import (
    MemoryLayerKV,
    MemorySnapshot,
    QuantFormat,
    compute_model_identify,
    shift_rope_keys,
)
from .router import MoKVRouter, MoKVRouterConfig, RouteDecision, RouterDecodeState
from .store import MemoryMetadata, ShardedMoKVStore, SupersededRecord


@dataclass
class RememberResult:
    """Summary returned by `engine.remember()`."""

    stored_ids: list[str]
    total_bytes: int
    superseded: list[SupersededRecord]
    chunks_skipped: int = 0


@dataclass
class GenerateResult:
    """Output and MoKV telemetry from a single generation."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    selected_experts_per_step: list[list[str]] = field(default_factory=list)
    unique_experts_used: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


class BaseMoKVEngine:
    """Abstract base class combining ShardedMoKVStore + MoKVRouter + Split-KV decode."""

    def __init__(
        self,
        model_name: str,
        model_identify: str,
        store_dir: str | Path,
        quant_format: QuantFormat = QuantFormat.INT4_G32,
        router_config: MoKVRouterConfig | None = None,
        chunk_config: ChunkConfig | None = None,
        supersede_jaccard: float = 0.70,
        kv_capacity: int = 1024,
        lru_cache_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.model_identify = model_identify
        self.quant_format = quant_format
        self.supersede_jaccard = supersede_jaccard
        self.kv_capacity = kv_capacity
        self.chunk_config = chunk_config or ChunkConfig()
        self.store = ShardedMoKVStore(store_dir, model_identify)
        self.router = MoKVRouter(
            router_config or MoKVRouterConfig(),
            token_decoder=getattr(self, "_token_decoder", None),
        )
        self._lru: OrderedDict[str, MemorySnapshot] = OrderedDict()
        self._lru_cap = max(1, lru_cache_size)
        self.reload_index()

    def reload_index(self) -> int:
        """Load all persisted `.mokv` experts in this model namespace into the router."""
        self.router.clear()
        self._lru.clear()
        count = 0
        for mem_id in self.store.list_ids():
            meta = self.store.load_metadata(mem_id)
            key_matrix = self.store.load_key_matrix(mem_id)
            toks = meta.token_ids if (meta and meta.token_ids) else []
            ts = meta.timestamp if meta else 0.0
            ns = meta.namespace if meta else "default"
            src = meta.source if meta else ""
            if not toks and meta and meta.text:
                toks = self.encode_tokens(meta.text)
            self.router.add_expert(
                mem_id=mem_id,
                token_ids=toks,
                key_matrix=key_matrix,
                timestamp=ts,
                namespace=ns,
                source=src,
            )
            count += 1
        return count

    def _get_snapshot(self, mem_id: str) -> MemorySnapshot:
        snap = self._lru.get(mem_id)
        if snap is not None:
            self._lru.move_to_end(mem_id)
            return snap
        snap = self.store.load(mem_id)
        self._lru[mem_id] = snap
        while len(self._lru) > self._lru_cap:
            self._lru.popitem(last=False)
        return snap

    def encode_tokens(self, text: str) -> list[int]:
        raise NotImplementedError

    def encode_snapshot(
        self, text: str, token_ids: Sequence[int]
    ) -> MemorySnapshot:
        raise NotImplementedError

    def remember(
        self,
        text: str,
        namespace: str = "default",
        source: str = "",
        tags: Sequence[str] = (),
        chunk: bool = True,
    ) -> RememberResult:
        """Chunk, encode into `.mokv`, supersede near-duplicates, and index."""
        if chunk:
            blocks = chunk_text(text, source=source, config=self.chunk_config)
        else:
            from .chunker import BlockChunk

            blocks = [BlockChunk(index=0, text=text.strip(), source=source)] if text.strip() else []

        stored_ids: list[str] = []
        total_bytes = 0
        all_superseded: list[SupersededRecord] = []

        for blk in blocks:
            toks = self.encode_tokens(blk.text)
            if not toks:
                continue
            snap = self.encode_snapshot(blk.text, toks)
            meta = MemoryMetadata(
                mem_id="",
                model_identify=self.model_identify,
                text=blk.text,
                token_ids=toks,
                namespace=namespace,
                source=blk.source,
                timestamp=time.time(),
                tags=list(tags),
            )
            mem_id, nbytes, superseded = self.store.upsert(
                snap,
                metadata=meta,
                supersede_jaccard=self.supersede_jaccard,
            )
            for rec in superseded:
                self.router.remove_expert(rec.mem_id)
                self._lru.pop(rec.mem_id, None)
            all_superseded.extend(superseded)

            self.router.add_expert(
                mem_id=mem_id,
                token_ids=toks,
                key_matrix=snap.key_matrix,
                timestamp=meta.timestamp,
                namespace=namespace,
                source=blk.source,
            )
            self._lru[mem_id] = snap
            self._lru.move_to_end(mem_id)
            while len(self._lru) > self._lru_cap:
                self._lru.popitem(last=False)
            stored_ids.append(mem_id)
            total_bytes += nbytes

        # Atomic parent-source upsert: retire any stale chunks for the same (namespace, source)
        if source and stored_ids:
            stale_src = self.store.remove_by_source(
                namespace=namespace,
                source=source,
                exclude_ids=set(stored_ids),
            )
            for rec in stale_src:
                self.router.remove_expert(rec.mem_id)
                self._lru.pop(rec.mem_id, None)
            all_superseded.extend(stale_src)

        return RememberResult(
            stored_ids=stored_ids,
            total_bytes=total_bytes,
            superseded=all_superseded,
        )

    def forget(self, mem_id: str) -> bool:
        """Strictly delete a `.mokv` expert from disk, router, and LRU cache."""
        self.router.remove_expert(mem_id)
        self._lru.pop(mem_id, None)
        return self.store.remove(mem_id)

    def list_experts(self, namespace: str | None = None) -> list[dict]:
        """List stored `.mokv` experts with header & metadata summaries."""
        out: list[dict] = []
        for mem_id in self.store.list_ids(namespace=namespace):
            info = self.store.inspect(mem_id)
            info["mem_id"] = mem_id
            out.append(info)
        return out

    def route_debug(
        self, query: str, namespace: str | None = None
    ) -> RouteDecision:
        """Run a single Step-0 routing scan on `query` and return full diagnostics."""
        toks = self.encode_tokens(query)
        return self.router.route(toks, namespace=namespace, is_step0=True)

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        mokv_mode: str = "auto",
        namespace: str = "default",
    ) -> GenerateResult:
        raise NotImplementedError

    def generate_stream(
        self,
        messages: Sequence[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        mokv_mode: str = "auto",
        namespace: str = "default",
    ) -> Iterator[str]:
        res = self.generate(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            mokv_mode=mokv_mode,
            namespace=namespace,
        )
        if not res.text:
            return
        parts = res.text.split(" ")
        for idx, piece in enumerate(parts):
            yield piece + (" " if idx + 1 < len(parts) else "")


class MockMoKVEngine(BaseMoKVEngine):
    """Deterministic zero-GPU MoKV engine for unit tests, CI, and offline demos."""

    def __init__(
        self,
        store_dir: str | Path,
        model_name: str = "mock-mokv-tiny",
        quant_format: QuantFormat = QuantFormat.INT4_G32,
        n_layers: int = 2,
        n_heads: int = 2,
        head_dim: int = 32,
        addr_dim: int = 32,
        router_config: MoKVRouterConfig | None = None,
        supersede_jaccard: float = 0.70,
    ) -> None:
        self._n_layers = n_layers
        self._n_heads = n_heads
        self._head_dim = head_dim
        self._addr_dim = addr_dim
        model_identify = compute_model_identify(
            model_family="mock",
            weight_identity=model_name,
            layout_tag=f"h{n_heads}_d{head_dim}",
            kv_layer_ids=list(range(n_layers)),
            quant_format=quant_format,
        )
        super().__init__(
            model_name=model_name,
            model_identify=model_identify,
            store_dir=store_dir,
            quant_format=quant_format,
            router_config=router_config,
            supersede_jaccard=supersede_jaccard,
        )

    def encode_tokens(self, text: str) -> list[int]:
        import re

        words = re.findall(r"[A-Za-z0-9_]+", text.lower())
        return [
            int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
            % 50000
            + 1
            for w in words
        ]

    def encode_snapshot(
        self, text: str, token_ids: Sequence[int]
    ) -> MemorySnapshot:
        seq_len = max(1, len(token_ids))
        rng = np.random.default_rng(
            int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        )
        key_matrix = rng.standard_normal((seq_len, self._addr_dim)).astype(np.float32)
        layers = [
            MemoryLayerKV(
                layer_id=lid,
                k=rng.standard_normal((self._n_heads, seq_len, self._head_dim)).astype(
                    np.float32
                ),
                v=rng.standard_normal((self._n_heads, seq_len, self._head_dim)).astype(
                    np.float32
                ),
            )
            for lid in range(self._n_layers)
        ]
        return MemorySnapshot(
            model_identify=self.model_identify,
            quant_format=self.quant_format,
            seq_len=seq_len,
            key_matrix=key_matrix,
            kv_layers=layers,
        )

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        mokv_mode: str = "auto",
        namespace: str = "default",
    ) -> GenerateResult:
        t0 = time.perf_counter()
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        prompt_toks = self.encode_tokens(prompt_text)

        selected_ids: list[str] = []
        if mokv_mode != "off" and len(self.router) > 0:
            state = RouterDecodeState()
            decision = self.router.route(
                prompt_toks,
                open_prompt_token_ids=prompt_toks,
                namespace=namespace,
                state=state,
                is_step0=True,
            )
            selected_ids = decision.selected_ids

        if selected_ids:
            snippets = []
            for mid in selected_ids:
                meta = self.store.load_metadata(mid)
                if meta and meta.text:
                    snippets.append(f"[{mid[:8]}] {meta.text.splitlines()[0][:120]}")
            reply = "MoKV recalled: " + " | ".join(snippets)
        else:
            reply = "No MoKV expert activated."

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        comp_toks = self.encode_tokens(reply)
        return GenerateResult(
            text=reply[: max(1, max_tokens * 4)],
            prompt_tokens=len(prompt_toks),
            completion_tokens=len(comp_toks),
            selected_experts_per_step=[selected_ids] if selected_ids else [],
            unique_experts_used=list(selected_ids),
            elapsed_ms=elapsed_ms,
        )


class TransformersMoKVEngine(BaseMoKVEngine):
    """PyTorch + HuggingFace Transformers Unified Split-KV MoKV engine.

    Prompt prefill is kept 100% unmodified; `.mokv` experts are dynamically
    routed and concatenated onto the KV bank at decode time without mutating
    the prompt KV prefix.
    """

    def __init__(
        self,
        model_id_or_path: str,
        store_dir: str | Path,
        quant_format: QuantFormat = QuantFormat.INT4_G32,
        device: str = "auto",
        dtype: str = "auto",
        load_in_4bit: bool = False,
        router_config: MoKVRouterConfig | None = None,
        supersede_jaccard: float = 0.70,
        kv_capacity: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        torch_dtype = (
            torch.bfloat16
            if dtype == "auto" and torch.cuda.is_available()
            else (
                getattr(torch, dtype)
                if dtype != "auto"
                else torch.float32
            )
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "device_map": device if device != "cpu" else None,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path, **load_kwargs
        )
        if device == "cpu":
            self.model.to("cpu")
        self.model.eval()
        self._device = next(self.model.parameters()).device

        cfg = getattr(self.model.config, "text_config", self.model.config)
        n_layers = int(getattr(cfg, "num_hidden_layers", None) or 0)
        layer_types = list(getattr(cfg, "layer_types", None) or [])
        sliding_win = getattr(cfg, "sliding_window", None)
        full_ids = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        if full_ids and sliding_win is not None and int(sliding_win) <= 256:
            # Small sliding-window layers (e.g. window=128) crop KV caches during encoding
            # and evict recent prefix tokens if external KV is injected; bind MoKV strictly
            # to full_attention layers so RoPE positions stay exact at any chunk length.
            self._kv_layer_ids = full_ids
        else:
            self._kv_layer_ids = list(range(n_layers))
        self._kv_layer_set = set(self._kv_layer_ids)

        per_layer = getattr(cfg, "per_layer_config", None)
        ref_cfg = per_layer[0] if (per_layer and n_layers > 0) else cfg
        n_attn_heads = int(getattr(ref_cfg, "num_attention_heads", None) or 1)
        n_kv_heads = int(getattr(ref_cfg, "num_key_value_heads", None) or n_attn_heads)
        head_dim = int(
            getattr(ref_cfg, "head_dim", None)
            or getattr(cfg, "global_head_dim", None)
            or (int(getattr(cfg, "hidden_size", None) or 64) // max(1, n_attn_heads))
        )

        model_family = str(getattr(cfg, "model_type", None) or "transformers")
        model_identify = compute_model_identify(
            model_family=model_family,
            weight_identity=str(model_id_or_path),
            layout_tag=f"h{n_kv_heads}_d{head_dim}_all{n_layers}",
            kv_layer_ids=self._kv_layer_ids,
            quant_format=quant_format,
        )
        self._head_dim = head_dim
        self._layer_inv_freqs = self._extract_per_layer_inv_freqs(
            cfg, n_layers, layer_types, head_dim
        )
        self._inv_freq = self._layer_inv_freqs.get(
            0, np.zeros(head_dim // 2, dtype=np.float64)
        )
        self._eos_ids = self._extract_eos_ids()
        self._turn_header, self._turn_header_ids = self._derive_turn_header()
        self._token_decoder = lambda tid: self.tokenizer.decode([tid], skip_special_tokens=True)
        self._max_tail_window = 512

        effective_router_cfg = router_config or MoKVRouterConfig(min_raw=0.25)

        super().__init__(
            model_name=str(model_id_or_path),
            model_identify=model_identify,
            store_dir=store_dir,
            quant_format=quant_format,
            router_config=effective_router_cfg,
            supersede_jaccard=supersede_jaccard,
            kv_capacity=kv_capacity,
        )

    def _derive_turn_header(self) -> tuple[str, list[int]]:
        """Derive canonical user-turn header automatically from chat_template (exp56/exp59/exp61)."""
        if getattr(self.tokenizer, "chat_template", None):
            marker = "__MOKV_ANCHOR__"
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False,
                add_generation_prompt=False,
            )
            if marker in rendered:
                hdr = rendered[: rendered.index(marker)]
                ids = list(self.tokenizer.encode(hdr, add_special_tokens=False))
                return hdr, ids
        bos = getattr(self.tokenizer, "bos_token", None) or ""
        if bos:
            return bos, list(self.tokenizer.encode(bos, add_special_tokens=False))
        return "", []

    def _extract_per_layer_inv_freqs(
        self, cfg: Any, n_layers: int, layer_types: list[str], head_dim: int
    ) -> dict[int, np.ndarray]:
        """Read exact per-layer rotary inv_freq tensors directly from the loaded model."""
        base = getattr(self.model, "model", self.model)
        base = getattr(base, "language_model", base)
        rotary = getattr(base, "rotary_emb", None)

        full_inv = None
        slid_inv = None
        shared_inv = None
        if rotary is not None:
            for attr, target in (
                ("full_attention_inv_freq", "full"),
                ("sliding_attention_inv_freq", "slid"),
                ("inv_freq", "shared"),
            ):
                t = getattr(rotary, attr, None)
                if t is not None:
                    arr = t.detach().float().cpu().numpy().astype(np.float64)
                    if target == "full":
                        full_inv = arr
                    elif target == "slid":
                        slid_inv = arr
                    else:
                        shared_inv = arr

        if shared_inv is None and full_inv is None:
            rope_theta = float(getattr(cfg, "rope_theta", None) or 10000.0)
            partial = float(getattr(cfg, "partial_rotary_factor", None) or 1.0)
            rotary_dim = max(2, int(round(head_dim * partial)) // 2 * 2)
            shared_inv = 1.0 / (
                rope_theta
                ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim))
            )

        out: dict[int, np.ndarray] = {}
        for lid in range(n_layers):
            lt = layer_types[lid] if lid < len(layer_types) else ""
            if lt == "full_attention" and full_inv is not None:
                out[lid] = full_inv
            elif lt == "sliding_attention" and slid_inv is not None:
                out[lid] = slid_inv
            elif shared_inv is not None:
                out[lid] = shared_inv
            elif full_inv is not None:
                out[lid] = full_inv
        return out

    def _extract_eos_ids(self) -> set[int]:
        ids: set[int] = set()
        for raw in (
            getattr(self.tokenizer, "eos_token_id", None),
            getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(raw, int):
                ids.add(raw)
            elif isinstance(raw, (list, tuple, set)):
                for v in raw:
                    if isinstance(v, int):
                        ids.add(v)
        return ids

    @staticmethod
    def _iter_cache_layers(pkv: Any) -> list[tuple[int, Any, Any]]:
        """Extract (layer_id, k, v) tuples across HF DynamicCache 4.x/5.x and legacy tuples."""
        if hasattr(pkv, "layers"):
            out = []
            for idx, layer in enumerate(pkv.layers):
                k = getattr(layer, "keys", None)
                v = getattr(layer, "values", None)
                out.append((idx, k, v))
            return out
        if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
            return [
                (i, pkv.key_cache[i], pkv.value_cache[i])
                for i in range(len(pkv.key_cache))
            ]
        return [(i, kv[0], kv[1]) for i, kv in enumerate(pkv)]

    def encode_tokens(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def encode_snapshot(
        self, text: str, token_ids: Sequence[int]
    ) -> MemorySnapshot:
        """Encode `.mokv` KV conditioned on the auto-derived turn header, then slice header off."""
        torch = self._torch
        hdr_ids = self._turn_header_ids
        h_len = len(hdr_ids)
        body_ids = list(token_ids)
        full_ids = hdr_ids + body_ids
        ids = torch.tensor([full_ids], dtype=torch.long, device=self._device)
        with torch.no_grad():
            embeds = self.model.get_input_embeddings()(
                torch.tensor([body_ids], dtype=torch.long, device=self._device)
            )[0].float().cpu().numpy()
            out = self.model(input_ids=ids, use_cache=True)
            pkv = out.past_key_values

        layers: list[MemoryLayerKV] = []
        for lid, k_t, v_t in self._iter_cache_layers(pkv):
            if k_t is None or v_t is None or lid not in self._kv_layer_set:
                continue
            k_np = k_t[0, :, h_len:, :].float().cpu().numpy()  # [n_kv_heads, seq_len, head_dim]
            v_np = v_t[0, :, h_len:, :].float().cpu().numpy()
            layers.append(MemoryLayerKV(layer_id=lid, k=k_np, v=v_np))

        return MemorySnapshot(
            model_identify=self.model_identify,
            quant_format=self.quant_format,
            seq_len=len(body_ids),
            key_matrix=embeds,
            kv_layers=layers,
        )

    def _build_turn_cache(
        self,
        prefix_kv: list[tuple[Any, Any]],
        selected_ids: Sequence[str],
        prefix_len: int,
    ) -> tuple[Any, int]:
        """Compose cached prefix KV + turn-interior RoPE-shifted `.mokv` KV in a model-aware DynamicCache."""
        from transformers.cache_utils import DynamicCache

        torch = self._torch
        try:
            cache = DynamicCache(config=self.model.config)
        except TypeError:
            cache = DynamicCache()

        if not selected_ids:
            for lid, (pk, pv) in enumerate(prefix_kv):
                cache.update(pk.clone(), pv.clone(), lid)
                if hasattr(cache, "layers") and lid < len(cache.layers):
                    if hasattr(cache.layers[lid], "cumulative_length"):
                        cache.layers[lid].cumulative_length = prefix_len
            return cache, 0

        snaps = [self._get_snapshot(mid) for mid in selected_ids]
        budget = self.kv_capacity
        mem_slices: list[tuple[MemorySnapshot, int]] = []
        total_mem = 0
        for snap in snaps:
            min_layer_len = (
                min(l.seq_len for l in snap.kv_layers)
                if snap.kv_layers
                else snap.seq_len
            )
            take = min(snap.seq_len, min_layer_len, max(0, budget - total_mem))
            if take <= 0:
                break
            mem_slices.append((snap, take))
            total_mem += take

        # Mount rank #1 LAST (closest to query tokens) so positional recency aligns
        # with router rank while preserving rank-#1 priority for kv_capacity budgeting.
        mem_slices.reverse()

        h_len = len(self._turn_header_ids)
        layer_maps = [{l.layer_id: l for l in snap.kv_layers} for snap, _ in mem_slices]
        for lid, (pk, pv) in enumerate(prefix_kv):
            inv_f = self._layer_inv_freqs.get(lid, self._inv_freq)
            if lid not in self._kv_layer_set:
                # Non-MoKV sliding-window layer: shift prefix_kv Keys by +total_mem so
                # they stay immediately adjacent to the query at (prefix_len + total_mem)
                # inside the sliding window (preserving exact relative RoPE distances).
                if total_mem > 0 and pk.shape[2] > 0:
                    pk_shifted = shift_rope_keys(
                        pk[0].float().cpu().numpy(), total_mem, inv_f
                    )
                    pk_use = (
                        torch.from_numpy(pk_shifted)
                        .unsqueeze(0)
                        .to(device=pk.device, dtype=pk.dtype)
                    )
                else:
                    pk_use = pk.clone()
                pv_use = pv.clone()
                # DynamicSlidingWindowLayer.get_mask_sizes() expects buffer length ==
                # min(sliding_window - 1, cumulative_length). When prefix_len < sliding_window - 1
                # and total_mem > 0, left-pad neutral zero slots so shifted prefix_kv sits at
                # the right end immediately adjacent to query positions [prefix_len + total_mem ..].
                sw = None
                if hasattr(cache, "layers") and lid < len(cache.layers):
                    sw = getattr(cache.layers[lid], "sliding_window", None)
                if sw is not None and total_mem > 0:
                    target_len = min(int(sw) - 1, prefix_len + total_mem)
                    pad_len = target_len - int(pk_use.shape[2])
                    if pad_len > 0:
                        k_pad = torch.zeros(
                            (pk_use.shape[0], pk_use.shape[1], pad_len, pk_use.shape[3]),
                            device=pk_use.device,
                            dtype=pk_use.dtype,
                        )
                        v_pad = torch.zeros(
                            (pv_use.shape[0], pv_use.shape[1], pad_len, pv_use.shape[3]),
                            device=pv_use.device,
                            dtype=pv_use.dtype,
                        )
                        pk_use = torch.cat([k_pad, pk_use], dim=2)
                        pv_use = torch.cat([v_pad, pv_use], dim=2)
                cache.update(pk_use, pv_use, lid)
                if hasattr(cache, "layers") and lid < len(cache.layers):
                    if hasattr(cache.layers[lid], "cumulative_length"):
                        cache.layers[lid].cumulative_length = prefix_len + total_mem
                continue
            cache.update(pk.clone(), pv.clone(), lid)
            if hasattr(cache, "layers") and lid < len(cache.layers):
                if hasattr(cache.layers[lid], "cumulative_length"):
                    cache.layers[lid].cumulative_length = prefix_len

            cur_pos = prefix_len
            for (snap, take), lmap in zip(mem_slices, layer_maps):
                layer = lmap.get(lid)
                if layer is None:
                    mk = torch.zeros(
                        (1, pk.shape[1], take, pk.shape[3]),
                        device=pk.device,
                        dtype=pk.dtype,
                    )
                    mv = torch.zeros(
                        (1, pv.shape[1], take, pv.shape[3]),
                        device=pv.device,
                        dtype=pv.dtype,
                    )
                else:
                    # Expert body tokens were encoded at [h_len .. h_len+take-1]; shift by (cur_pos - h_len).
                    k_np = shift_rope_keys(layer.k[:, :take, :], cur_pos - h_len, inv_f)
                    mk = (
                        torch.from_numpy(k_np)
                        .unsqueeze(0)
                        .to(device=pk.device, dtype=pk.dtype)
                    )
                    mv = (
                        torch.from_numpy(layer.v[:, :take, :])
                        .unsqueeze(0)
                        .to(device=pv.device, dtype=pv.dtype)
                    )
                cache.update(mk, mv, lid)
                cur_pos += take

        return cache, total_mem

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        mokv_mode: str = "auto",
        namespace: str = "default",
    ) -> GenerateResult:
        torch = self._torch
        t0 = time.perf_counter()

        msg_list = list(messages)
        if getattr(self.tokenizer, "chat_template", None):
            prompt_str = self.tokenizer.apply_chat_template(
                msg_list, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msg_list
            )
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        if not prompt_ids:
            return GenerateResult(text="", prompt_tokens=0, completion_tokens=0)

        # Locate the final user message for clean user-only Step-0 routing & turn-interior split (exp59/62/66/70)
        last_user_text = ""
        for m in reversed(msg_list):
            if m.get("role") == "user" and m.get("content"):
                last_user_text = str(m["content"])
                break
        user_query_ids = (
            self.encode_tokens(last_user_text) if last_user_text else list(prompt_ids)
        )

        # Adaptive turn-interior split: full user turn up to max_tail_window (512), O(1) tail beyond!
        split_idx = max(1, len(prompt_ids) - 1)
        if last_user_text and last_user_text in prompt_str:
            u_pos = prompt_str.rfind(last_user_text)
            u_start = len(self.tokenizer.encode(prompt_str[:u_pos], add_special_tokens=False))
            split_idx = max(u_start, len(prompt_ids) - self._max_tail_window)
            split_idx = max(1, min(split_idx, len(prompt_ids) - 1))

        prefix_ids = prompt_ids[:split_idx]
        suffix_ids = prompt_ids[split_idx:]
        L1 = len(prefix_ids)
        L2 = len(suffix_ids)

        # Prefill immutable prefix ONCE (100% prefix-cache friendly!)
        with torch.no_grad():
            pre_out = self.model(
                input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=self._device),
                use_cache=True,
            )
            prefix_kv = [
                (k.clone(), v.clone())
                for _lid, k, v in self._iter_cache_layers(pre_out.past_key_values)
                if k is not None and v is not None
            ]

        rolling = list(user_query_ids)
        generated: list[int] = []
        state = RouterDecodeState()
        selected_per_step: list[list[str]] = []
        unique_used: list[str] = []

        active_ids: list[str] | None = None
        active_cache: Any = None
        mem_len = 0
        next_logits: Any = None

        for step in range(max_tokens):
            if mokv_mode != "off" and len(self.router) > 0:
                decision = self.router.route(
                    user_query_ids if step == 0 else rolling,
                    open_prompt_token_ids=prompt_ids,
                    namespace=namespace,
                    state=state,
                    is_step0=(step == 0),
                )
                new_ids = decision.selected_ids
            else:
                new_ids = []

            selected_per_step.append(list(new_ids))
            for mid in new_ids:
                if mid not in unique_used:
                    unique_used.append(mid)

            if active_ids is None or new_ids != active_ids:
                active_ids = list(new_ids)
                active_cache, mem_len = self._build_turn_cache(prefix_kv, active_ids, L1)
                tail_ids = suffix_ids + generated
                T = len(tail_ids)
                pos_tail = torch.arange(
                    L1 + mem_len, L1 + mem_len + T, dtype=torch.long, device=self._device
                )
                with torch.no_grad():
                    out = self.model(
                        input_ids=torch.tensor([tail_ids], dtype=torch.long, device=self._device),
                        past_key_values=active_cache,
                        position_ids=pos_tail.unsqueeze(0),
                        cache_position=pos_tail,
                        use_cache=True,
                    )
                active_cache = out.past_key_values
                next_logits = out.logits[:, -1, :]

            if temperature > 1e-5:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                tok = int(torch.multinomial(probs, num_samples=1).item())
            else:
                tok = int(torch.argmax(next_logits, dim=-1).item())

            if tok in self._eos_ids:
                break
            generated.append(tok)
            rolling.append(tok)

            if step + 1 < max_tokens:
                cur_pos = L1 + mem_len + L2 + len(generated) - 1
                pos_cur = torch.tensor([cur_pos], dtype=torch.long, device=self._device)
                with torch.no_grad():
                    out = self.model(
                        input_ids=torch.tensor([[tok]], dtype=torch.long, device=self._device),
                        past_key_values=active_cache,
                        position_ids=pos_cur.unsqueeze(0),
                        cache_position=pos_cur,
                        use_cache=True,
                    )
                active_cache = out.past_key_values
                next_logits = out.logits[:, -1, :]

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GenerateResult(
            text=text,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(generated),
            selected_experts_per_step=selected_per_step,
            unique_experts_used=unique_used,
            elapsed_ms=elapsed_ms,
        )
