"""Block-aware text chunker and lightweight write gate for MoKV ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_BLOCK_SEPARATOR = "<|yoroxi_block|>"

_CHAT_WRAPPER_RE = re.compile(
    r"<\|(?:im_start|im_end|start_of_turn|end_of_turn|eot_id|begin_of_text)\|>"
    r"(?:system|user|assistant|model|tool)?\s*",
    re.IGNORECASE,
)

_PII_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)

_FILLER_RE = re.compile(
    r"^(?:ok|okay|thanks|thank you|got it|sure|yes|no|hello|hi|bye)[.!?\s]*$",
    re.IGNORECASE,
)


@dataclass
class ChunkConfig:
    """Parameters for splitting documents or prompts into `.mokv` blocks."""

    block_separator: str = DEFAULT_BLOCK_SEPARATOR
    max_chars: int = 1024  # keeps dense code chunks (~250-350 tok) safely below 512-tok sliding windows
    min_chars: int = 24
    strip_wrappers: bool = True
    enable_pii_gate: bool = True
    enable_filler_gate: bool = True


@dataclass
class BlockChunk:
    """A single harvested text block ready for `.mokv` encoding."""

    index: int
    text: str
    source: str = ""


def strip_chat_wrappers(text: str) -> str:
    """Strip common chat-template control tokens so raw facts stay clean."""
    return _CHAT_WRAPPER_RE.sub("", text).strip()


def should_store_block(text: str, config: ChunkConfig | None = None) -> tuple[bool, str]:
    """Lightweight 0-byte write gate rejecting secrets/PII and trivial filler."""
    cfg = config or ChunkConfig()
    s = text.strip()
    if len(s) < cfg.min_chars:
        return False, "too_short"
    if cfg.enable_pii_gate:
        for pat in _PII_PATTERNS:
            if pat.search(s):
                return False, "pii_or_secret"
    if cfg.enable_filler_gate and _FILLER_RE.match(s):
        return False, "filler"
    return True, "accept"


def _split_long_block(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    # Prefer splitting on double-newline (paragraphs / functions / structs)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                out.append("\n\n".join(buf))
                buf, buf_len = [], 0
            # Fallback line-level split
            lines = para.splitlines()
            lbuf: list[str] = []
            llen = 0
            for ln in lines:
                if len(ln) > max_chars:
                    if lbuf:
                        out.append("\n".join(lbuf))
                        lbuf, llen = [], 0
                    for i in range(0, len(ln), max_chars):
                        out.append(ln[i : i + max_chars])
                    continue
                if llen + len(ln) + (1 if lbuf else 0) > max_chars and lbuf:
                    out.append("\n".join(lbuf))
                    lbuf, llen = [], 0
                lbuf.append(ln)
                llen += len(ln) + (1 if len(lbuf) > 1 else 0)
            if lbuf:
                out.append("\n".join(lbuf))
        elif buf_len + len(para) + 2 > max_chars and buf:
            out.append("\n\n".join(buf))
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += len(para) + 2
    if buf:
        out.append("\n\n".join(buf))
    return out


def chunk_text(
    text: str,
    source: str = "",
    config: ChunkConfig | None = None,
) -> list[BlockChunk]:
    """Split text into intact MoKV blocks, honoring `<|yoroxi_block|>` boundaries."""
    cfg = config or ChunkConfig()
    if cfg.block_separator and cfg.block_separator in text:
        raw_blocks = text.split(cfg.block_separator)
    else:
        raw_blocks = [text]

    chunks: list[BlockChunk] = []
    idx = 0
    for raw in raw_blocks:
        cleaned = strip_chat_wrappers(raw) if cfg.strip_wrappers else raw.strip()
        if not cleaned:
            continue
        for piece in _split_long_block(cleaned, cfg.max_chars):
            ok, _ = should_store_block(piece, cfg)
            if not ok:
                continue
            chunks.append(BlockChunk(index=idx, text=piece, source=source))
            idx += 1
    return chunks
