"""Sharded disk store for `.mokv` experts with sidecar metadata & superseding.

Directory layout:
  <root>/<model_identify>/<id[0:2]>/<id[2:4]>/<id>.mokv
  <root>/<model_identify>/<id[0:2]>/<id[2:4]>/<id>.meta.json  (optional sidecar)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .format import (
    HEADER_SIZE,
    MAGIC,
    VERSION,
    MemorySnapshot,
    deserialize_mokv,
    inspect_mokv_file,
    serialize_mokv,
)

_SAFE_ID_RE = re.compile(r"\A[0-9a-fA-F_-]{4,64}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")


def _tokenize_for_jaccard(text: str) -> set[str]:
    toks = {m.group(0).lower() for m in _WORD_RE.finditer(text)}
    for m in _CJK_RE.finditer(text):
        seg = m.group(0)
        if len(seg) == 1:
            toks.add(seg)
        else:
            for i in range(len(seg) - 1):
                toks.add(seg[i : i + 2])
    return toks


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / float(union)


@dataclass
class MemoryMetadata:
    """Sidecar metadata stored alongside a `.mokv` file for CLI/export/routing."""

    mem_id: str
    model_identify: str
    text: str = ""
    token_ids: list[int] = field(default_factory=list)
    namespace: str = "default"
    source: str = ""
    timestamp: float = field(default_factory=time.time)
    tags: list[str] = field(default_factory=list)


@dataclass
class SupersededRecord:
    """Record of an older near-duplicate expert removed at write time."""

    mem_id: str
    jaccard: float


class ShardedMoKVStore:
    """Model-namespaced sharded `.mokv` store with Write-Time Superseding."""

    def __init__(self, root_dir: str | Path, model_identify: str) -> None:
        self.root_dir = Path(root_dir)
        self.model_identify = model_identify.lower()
        if not _HEX64_RE.fullmatch(self.model_identify):
            raise ValueError("model_identify must be a 64-hex-char SHA-256 string")

    @property
    def namespace_root(self) -> Path:
        return self.root_dir / self.model_identify

    def mokv_path(self, mem_id: str) -> Path:
        self._validate_id(mem_id)
        return self.namespace_root / mem_id[:2] / mem_id[2:4] / f"{mem_id}.mokv"

    def meta_path(self, mem_id: str) -> Path:
        self._validate_id(mem_id)
        return self.namespace_root / mem_id[:2] / mem_id[2:4] / f"{mem_id}.meta.json"

    @staticmethod
    def _validate_id(mem_id: str) -> None:
        if not _SAFE_ID_RE.fullmatch(mem_id):
            raise ValueError(f"Unsafe or invalid mem_id: {mem_id!r}")

    @staticmethod
    def _atomic_write_bytes(dst: Path, data: bytes) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
            os.replace(tmp_name, dst)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def derive_mem_id(snapshot: MemorySnapshot) -> str:
        h = hashlib.sha256()
        if snapshot.key_matrix.size > 0:
            h.update(snapshot.key_matrix.astype("<f4", copy=False).tobytes())
        h.update(int(snapshot.seq_len).to_bytes(4, "little"))
        return h.hexdigest()[:32]

    def remove_by_source(
        self,
        namespace: str,
        source: str,
        exclude_ids: set[str] | None = None,
    ) -> list[SupersededRecord]:
        """Atomically retire all prior `.mokv` chunks matching `(namespace, source)`."""
        if not source:
            return []
        excluded = exclude_ids or set()
        removed: list[SupersededRecord] = []
        for mem_id in self.list_ids():
            if mem_id in excluded:
                continue
            meta = self.load_metadata(mem_id)
            if meta is None or meta.namespace != namespace:
                continue
            if meta.source == source:
                self.remove(mem_id)
                removed.append(SupersededRecord(mem_id=mem_id, jaccard=1.0))
        return removed

    def find_near_duplicates(
        self,
        text: str,
        namespace: str = "default",
        supersede_jaccard: float = 0.70,
        exclude_id: str | None = None,
    ) -> list[SupersededRecord]:
        """Find existing experts in the same namespace with Jaccard >= threshold."""
        if supersede_jaccard <= 0.0 or not text.strip():
            return []
        new_tokens = _tokenize_for_jaccard(text)
        if not new_tokens:
            return []
        matches: list[SupersededRecord] = []
        for mem_id in self.list_ids():
            if exclude_id is not None and mem_id == exclude_id:
                continue
            meta = self.load_metadata(mem_id)
            if meta is None or meta.namespace != namespace or not meta.text:
                continue
            sim = _jaccard_similarity(new_tokens, _tokenize_for_jaccard(meta.text))
            if sim >= supersede_jaccard:
                matches.append(SupersededRecord(mem_id=mem_id, jaccard=sim))
        return matches

    def upsert(
        self,
        snapshot: MemorySnapshot,
        mem_id: str | None = None,
        metadata: MemoryMetadata | None = None,
        supersede_jaccard: float = 0.70,
    ) -> tuple[str, int, list[SupersededRecord]]:
        """Atomically save a `.mokv` snapshot and optional sidecar metadata.

        When `metadata` with non-empty `text` is provided and `supersede_jaccard > 0`,
        near-duplicate older experts in the same namespace are automatically removed.
        """
        if snapshot.model_identify.lower() != self.model_identify:
            raise ValueError(
                f"Snapshot model_identify {snapshot.model_identify} != store {self.model_identify}"
            )
        resolved_id = mem_id or self.derive_mem_id(snapshot)
        self._validate_id(resolved_id)

        # Serialize and atomically commit new files BEFORE removing superseded experts
        payload = serialize_mokv(snapshot)
        dst = self.mokv_path(resolved_id)
        self._atomic_write_bytes(dst, payload)

        if metadata is not None:
            meta_copy = MemoryMetadata(
                mem_id=resolved_id,
                model_identify=self.model_identify,
                text=metadata.text,
                token_ids=list(metadata.token_ids),
                namespace=metadata.namespace,
                source=metadata.source,
                timestamp=metadata.timestamp or time.time(),
                tags=list(metadata.tags),
            )
            mp = self.meta_path(resolved_id)
            meta_bytes = json.dumps(
                asdict(meta_copy), ensure_ascii=False, indent=2
            ).encode("utf-8")
            self._atomic_write_bytes(mp, meta_bytes)

        superseded: list[SupersededRecord] = []
        if metadata is not None and metadata.text and supersede_jaccard > 0.0:
            superseded = self.find_near_duplicates(
                metadata.text,
                namespace=metadata.namespace,
                supersede_jaccard=supersede_jaccard,
                exclude_id=resolved_id,
            )
            for rec in superseded:
                self.remove(rec.mem_id)

        return resolved_id, len(payload), superseded

    def load(self, mem_id: str) -> MemorySnapshot:
        """Load and validate a `.mokv` snapshot."""
        p = self.mokv_path(mem_id)
        if not p.exists():
            raise FileNotFoundError(f"MoKV expert not found: {p}")
        return deserialize_mokv(
            p.read_bytes(), expected_model_identify=self.model_identify
        )

    def load_key_matrix(self, mem_id: str) -> np.ndarray:
        """Read only the 64-byte header + addressing key_matrix without dequantizing KV."""
        import struct

        p = self.mokv_path(mem_id)
        with p.open("rb") as f:
            hdr = f.read(HEADER_SIZE)
            if len(hdr) < HEADER_SIZE or hdr[:8] != MAGIC:
                raise ValueError(f"Invalid .mokv header: {p}")
            if hdr[8:40].hex() != self.model_identify:
                raise ValueError(f"model_identify mismatch in {p}")
            ver, _dt, _nl, _sl, m_k, d_a = struct.unpack_from("<6I", hdr, 40)
            if ver != VERSION:
                raise ValueError(f"Unsupported .mokv version {ver} in {p}")
            key_bytes = f.read(m_k * d_a * 2)
            if len(key_bytes) < m_k * d_a * 2:
                raise ValueError(f"Truncated key_matrix in {p}")
        return (
            np.frombuffer(key_bytes, dtype="<f2")
            .astype(np.float32)
            .reshape(m_k, d_a)
            .copy()
        )

    def load_metadata(self, mem_id: str) -> MemoryMetadata | None:
        """Load optional sidecar metadata if present (tolerates corrupt JSON)."""
        mp = self.meta_path(mem_id)
        if not mp.exists():
            return None
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        return MemoryMetadata(
            mem_id=str(raw.get("mem_id", mem_id)),
            model_identify=str(raw.get("model_identify", self.model_identify)),
            text=str(raw.get("text", "")),
            token_ids=[int(t) for t in raw.get("token_ids", []) if isinstance(t, int)],
            namespace=str(raw.get("namespace", "default")),
            source=str(raw.get("source", "")),
            timestamp=float(raw.get("timestamp", 0.0)),
            tags=[str(t) for t in raw.get("tags", [])] if isinstance(raw.get("tags"), list) else [],
        )

    def remove(self, mem_id: str) -> bool:
        """Strictly delete both `.mokv` and `.meta.json` (exact unlearning)."""
        removed = False
        for p in (self.mokv_path(mem_id), self.meta_path(mem_id)):
            try:
                p.unlink()
                removed = True
            except FileNotFoundError:
                pass
        return removed

    def list_ids(self, namespace: str | None = None) -> list[str]:
        """List all valid `.mokv` IDs under this model namespace."""
        if not self.namespace_root.exists():
            return []
        ids: list[str] = []
        for p in sorted(self.namespace_root.rglob("*.mokv")):
            mem_id = p.stem
            if not _SAFE_ID_RE.fullmatch(mem_id):
                continue
            if namespace is not None:
                meta = self.load_metadata(mem_id)
                if meta is None or meta.namespace != namespace:
                    continue
            ids.append(mem_id)
        return ids

    def clear(self) -> int:
        """Remove all `.mokv` experts under this model namespace."""
        ids = self.list_ids()
        for mem_id in ids:
            self.remove(mem_id)
        return len(ids)

    def inspect(self, mem_id: str) -> dict:
        """Return header info + sidecar metadata for `mem_id`."""
        info = inspect_mokv_file(self.mokv_path(mem_id))
        meta = self.load_metadata(mem_id)
        if meta is not None:
            info["metadata"] = {
                "namespace": meta.namespace,
                "source": meta.source,
                "timestamp": meta.timestamp,
                "tags": meta.tags,
                "text_preview": meta.text[:240],
                "text_chars": len(meta.text),
                "n_token_ids": len(meta.token_ids),
            }
        return info

    def export_jsonl(self, out_path: str | Path, namespace: str | None = None) -> int:
        """Export original texts & metadata to portable JSONL for model migration."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open("w", encoding="utf-8") as f:
            for mem_id in self.list_ids(namespace=namespace):
                meta = self.load_metadata(mem_id)
                if meta is None or not meta.text:
                    continue
                record = {
                    "mem_id": mem_id,
                    "source_model_identify": self.model_identify,
                    "namespace": meta.namespace,
                    "source": meta.source,
                    "timestamp": meta.timestamp,
                    "tags": meta.tags,
                    "text": meta.text,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        return count

    @staticmethod
    def iter_export_jsonl(in_path: str | Path) -> Iterable[dict]:
        """Yield exported records from a portable JSONL file."""
        with Path(in_path).open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                yield json.loads(s)
