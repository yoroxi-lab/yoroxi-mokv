"""Model-agnostic IDF + Hidden-State MoKV Router.

Implements the empirically verified Unified Split-KV MoKV routing stack:
  - IDF-weighted token overlap + optional cosine embedding MaxSim
  - Dynamic z-score threshold z0 = clamp(0.50 + 0.60 * sqrt(2*ln(N)), 1.35, 2.45)
  - Absolute raw-score floor (`min_raw`) and median margin (`min_margin`)
  - Saturating Residual-Novelty Gate (`novelty_tau = 0.35`) against self-echo
  - Asymmetric Switch Hysteresis (`hyst_z = 0.65`, `switch_margin = 0.04`, `grace_steps = 3`)
  - Routing MMR Gate (`mmr_overlap = 0.60`) preventing stale co-activation in top_k >= 2
  - Chronological tie-breaker (`time_bonus = 0.04`) for fact/code overwrite
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

_STOPWORDS = frozenset(
    {
        "is", "in", "to", "of", "on", "at", "by", "as", "an", "be", "or", "it",
        "do", "did", "we", "he", "my", "so", "no", "up",
        "the", "and", "for", "that", "this", "with", "from", "what", "which",
        "are", "was", "were", "has", "have", "does", "use", "any", "all",
        "can", "you", "your", "not", "but", "into", "exact", "command",
        "commands", "example", "examples", "answer", "question", "log",
        "context", "more", "both", "first", "then", "give",
        "です", "ます", "する", "した", "して", "から", "まで", "について",
        "ください", "ある", "いる", "なる",
    }
)
_CONTENT_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9_]{1,}|[\u30a0-\u30ff\u4e00-\u9fff]+|[\u3040-\u309f]{2,}"
)


def is_content_token(tok_str: str) -> bool:
    """Return True if a decoded token carries lexical content (EN len>=2, CJK/Katakana, JP len>=2)."""
    s = tok_str.strip()
    if not s or s.lower() in _STOPWORDS:
        return False
    return bool(_CONTENT_RE.search(s))


@dataclass
class MoKVRouterConfig:
    """Configuration for MoKV dynamic decode-time expert routing."""

    top_k: int = 2
    window_tokens: int = 16
    z0: float = 0.0  # 0 => auto clamp(0.50 + 0.60 * sqrt(2 * ln(N)), 1.35, 2.45)
    min_raw: float = 0.14
    min_margin: float = 0.03
    min_hits: int = 3
    step0_window: int = 12
    step0_stride: int = 4
    content_token_filter: bool = True
    hyst_z: float = 0.65
    switch_margin: float = 0.04
    grace_steps: int = 3
    mmr_overlap: float = 0.60
    secondary_ratio: float = 0.0  # optional rank>=2 relative score floor (e.g. 0.65 for single-fact precision)
    time_bonus: float = 0.04
    novelty_tau: float = 0.35
    step0_gamma: float = 0.995
    emb_weight: float = 0.35  # blend weight when query_embeddings are supplied


@dataclass
class _ExpertEntry:
    mem_id: str
    token_ids: list[int]
    token_set: set[int]
    key_matrix: np.ndarray | None  # [m_k, d_a] L2-normalized float32
    timestamp: float
    namespace: str
    source: str = ""


@dataclass
class RouterDecodeState:
    """Mutable per-generation state for Asymmetric Switch Hysteresis."""

    active_ids: list[str] = field(default_factory=list)
    active_raw_scores: dict[str, float] = field(default_factory=dict)
    empty_streak: int = 0


@dataclass
class RouteCandidate:
    """Per-expert routing diagnostics."""

    mem_id: str
    raw_score: float
    effective_score: float
    z_score: float
    idf_score: float
    emb_score: float
    novelty_scale: float
    time_bonus: float
    selected: bool = False
    hysteresis_kept: bool = False
    mmr_rejected_by: str | None = None
    source: str = ""


@dataclass
class RouteDecision:
    """Result of a single MoKV routing step."""

    selected_ids: list[str]
    abstained: bool
    z_threshold: float
    median_score: float
    candidates: list[RouteCandidate]


class MoKVRouter:
    """Dynamic per-step MoKV expert router."""

    def __init__(
        self,
        config: MoKVRouterConfig | None = None,
        token_decoder: Callable[[int], str] | None = None,
    ) -> None:
        self.config = config or MoKVRouterConfig()
        self._token_decoder = token_decoder
        self._content_cache: dict[int, bool] = {}
        self._digit_cache: dict[int, tuple[str, bool] | None] = {}
        self._entries: dict[str, _ExpertEntry] = {}
        self._df: dict[int, int] = {}
        self._postings: dict[int, set[str]] = {}

    def _filter_tokens(self, token_ids: Sequence[int]) -> list[int]:
        if not self.config.content_token_filter or self._token_decoder is None:
            return [int(t) for t in token_ids]
        out: list[int] = []
        num_buf = ""

        def _flush_num() -> None:
            nonlocal num_buf
            if len(num_buf) >= 2:
                out.append(-1 - (zlib.crc32(num_buf.encode("ascii")) & 0x7FFFFFFF))
            num_buf = ""

        for raw_t in token_ids:
            tid = int(raw_t)
            ok = self._content_cache.get(tid)
            if ok is None:
                decoded = self._token_decoder(tid)
                ok = is_content_token(decoded)
                self._content_cache[tid] = ok
                stripped = decoded.strip()
                if stripped and stripped.isascii() and stripped.isdigit():
                    has_lead_ws = decoded[0].isspace() if decoded else False
                    self._digit_cache[tid] = (stripped, has_lead_ws)
                else:
                    self._digit_cache[tid] = None
            dig = self._digit_cache.get(tid)
            if dig is not None:
                d_str, has_lead_ws = dig
                if has_lead_ws and num_buf:
                    _flush_num()
                num_buf += d_str
                continue
            if num_buf:
                _flush_num()
            if ok:
                out.append(tid)
        if num_buf:
            _flush_num()
        return out

    def __len__(self) -> int:
        return len(self._entries)

    def add_expert(
        self,
        mem_id: str,
        token_ids: Sequence[int],
        key_matrix: np.ndarray | None = None,
        timestamp: float = 0.0,
        namespace: str = "default",
        source: str = "",
    ) -> None:
        """Register or replace an expert in the routing index."""
        if mem_id in self._entries:
            self.remove_expert(mem_id)
        toks = self._filter_tokens(token_ids)
        if not toks:
            toks = [int(t) for t in token_ids]
        tset = set(toks)
        for t in tset:
            self._df[t] = self._df.get(t, 0) + 1
            plist = self._postings.get(t)
            if plist is None:
                self._postings[t] = {mem_id}
            else:
                plist.add(mem_id)

        km = None
        if key_matrix is not None and np.asarray(key_matrix).size > 0:
            arr = np.asarray(key_matrix, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            km = np.where(norms > 1e-6, arr / np.where(norms > 1e-6, norms, 1.0), 0.0)

        self._entries[mem_id] = _ExpertEntry(
            mem_id=mem_id,
            token_ids=toks,
            token_set=tset,
            key_matrix=km,
            timestamp=float(timestamp),
            namespace=namespace,
            source=source,
        )

    def remove_expert(self, mem_id: str) -> bool:
        """Remove an expert from the routing index."""
        entry = self._entries.pop(mem_id, None)
        if entry is None:
            return False
        for t in entry.token_set:
            new_df = self._df.get(t, 0) - 1
            if new_df <= 0:
                self._df.pop(t, None)
                self._postings.pop(t, None)
            else:
                self._df[t] = new_df
                plist = self._postings.get(t)
                if plist is not None:
                    plist.discard(mem_id)
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._df.clear()
        self._postings.clear()

    def idf(self, token_id: int) -> float:
        n = max(1, len(self._entries))
        df = self._df.get(token_id, 0)
        return math.log((n + 1.0) / (df + 1.0)) + 1.0

    def _idf_pair_overlap(self, a: _ExpertEntry, b: _ExpertEntry) -> float:
        """Symmetric max-IDF overlap between two experts (used by Routing MMR Gate)."""
        if not a.token_set or not b.token_set:
            return 0.0
        inter = a.token_set & b.token_set
        if not inter:
            return 0.0
        inter_w = sum(self.idf(t) for t in inter)
        w_a = sum(self.idf(t) for t in a.token_set)
        w_b = sum(self.idf(t) for t in b.token_set)
        denom = min(w_a, w_b)
        if denom <= 1e-12:
            return 0.0
        return inter_w / denom

    def _novelty_scale(self, entry: _ExpertEntry, open_set: set[int]) -> float:
        tau = self.config.novelty_tau
        if tau <= 0.0 or not open_set or not entry.token_set:
            return 1.0
        total_w = sum(self.idf(t) for t in entry.token_set)
        if total_w <= 1e-12:
            return 1.0
        novel_w = sum(self.idf(t) for t in entry.token_set if t not in open_set)
        novelty_ratio = novel_w / total_w
        return min(1.0, novelty_ratio / tau)

    def _dynamic_z0(self, n_experts: int) -> float:
        if self.config.z0 > 0.0:
            return self.config.z0
        if n_experts <= 1:
            return 0.0
        if n_experts <= 3:
            return 0.90
        val = 0.50 + 0.60 * math.sqrt(2.0 * math.log(max(2, n_experts)))
        return max(1.35, min(4.50, val))

    def route(
        self,
        query_token_ids: Sequence[int],
        query_embeddings: np.ndarray | None = None,
        open_prompt_token_ids: Sequence[int] | None = None,
        namespace: str | None = None,
        state: RouterDecodeState | None = None,
        is_step0: bool = False,
    ) -> RouteDecision:
        """Score all experts and select up to `top_k` using z-gate, MMR, and hysteresis.

        When `is_step0=True`, scans the full `query_token_ids` with flat recency
        decay `step0_gamma` (0.995) so metadata anchors earlier in the prompt
        (e.g., `file_id_XXXX`) are never missed by the rolling decode window `W`.
        """
        entries = [
            e
            for e in self._entries.values()
            if namespace is None or e.namespace == namespace
        ]
        if not entries or not query_token_ids:
            if state is not None:
                state.empty_streak += 1
                if state.empty_streak > self.config.grace_steps:
                    state.active_ids.clear()
                    state.active_raw_scores.clear()
            return RouteDecision([], True, self._dynamic_z0(max(1, len(entries))), 0.0, [])

        # Content-token filtering & Step-0 sliding-window max-pool (exp68-exp73)
        w = self.config.window_tokens
        filtered_q = self._filter_tokens(query_token_ids)
        if not filtered_q:
            filtered_q = [int(t) for t in query_token_ids]

        q_windows: list[dict[int, float]] = []
        if is_step0:
            sw = self.config.step0_window
            st = max(1, self.config.step0_stride)
            if sw > 0 and len(filtered_q) > sw:
                for start in range(0, len(filtered_q), st):
                    chunk = filtered_q[start : start + sw]
                    if len(chunk) < 4 and start > 0:
                        break
                    q_windows.append({t: 1.0 for t in dict.fromkeys(chunk)})
            else:
                gamma = self.config.step0_gamma
                qw: dict[int, float] = {}
                n_q = len(filtered_q)
                for idx, tok in enumerate(filtered_q):
                    decay = gamma ** (n_q - 1 - idx) if gamma < 1.0 else 1.0
                    if decay > qw.get(tok, 0.0):
                        qw[tok] = decay
                q_windows.append(qw)
        else:
            q_toks = filtered_q[-w:] if w > 0 else filtered_q
            q_windows.append({t: 1.0 for t in dict.fromkeys(q_toks)})

        open_set = set(self._filter_tokens(open_prompt_token_ids)) if open_prompt_token_ids else set()
        use_min_hits = (
            self._token_decoder is not None
            and self.config.min_hits > 1
            and any(len(qw) >= self.config.min_hits for qw in q_windows)
        )

        # Normalize optional query embeddings
        q_emb = None
        if query_embeddings is not None and np.asarray(query_embeddings).size > 0:
            arr = np.asarray(query_embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if not is_step0 and w > 0 and arr.shape[0] > w:
                arr = arr[-w:]
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            q_emb = np.where(norms > 1e-6, arr / np.where(norms > 1e-6, norms, 1.0), 0.0)

        # Chronological normalization for time_bonus
        ts_vals = [e.timestamp for e in entries]
        ts_min, ts_max = min(ts_vals), max(ts_vals)
        ts_span = ts_max - ts_min

        # Use inverted-index candidate pruning for large banks when scoring IDF-only
        # (preserves exact full-bank population mean/std/median by accounting for n_zero).
        total_n = len(entries)
        score_entries = entries
        if q_emb is None and total_n > 64:
            q_tok_union: set[int] = set()
            for qw in q_windows:
                q_tok_union.update(qw.keys())
            hit_counts: dict[str, int] = {}
            for t in q_tok_union:
                plist = self._postings.get(t)
                if not plist:
                    continue
                for mid in plist:
                    hit_counts[mid] = hit_counts.get(mid, 0) + 1
            min_req = self.config.min_hits if use_min_hits else 1
            if state is not None:
                for aid in state.active_ids:
                    if aid in self._entries and hit_counts.get(aid, 0) < min_req:
                        hit_counts[aid] = min_req
            cand_ids = [mid for mid, cnt in hit_counts.items() if cnt >= min_req]
            if namespace is not None:
                score_entries = [self._entries[mid] for mid in cand_ids if self._entries[mid].namespace == namespace]
            else:
                score_entries = [self._entries[mid] for mid in cand_ids]

        raw_scores: list[float] = []
        cand_rows: list[RouteCandidate] = []
        q_idf_sums = [sum(self.idf(t) * wt for t, wt in qw.items()) for qw in q_windows]

        for e in score_entries:
            best_idf = 0.0
            for qw, q_idf_sum in zip(q_windows, q_idf_sums):
                if q_idf_sum <= 1e-12:
                    continue
                hits = 0
                inter_w = 0.0
                for t, wt in qw.items():
                    if t in e.token_set:
                        inter_w += self.idf(t) * wt
                        hits += 1
                if use_min_hits and hits < self.config.min_hits:
                    continue
                sc = inter_w / q_idf_sum
                if sc > best_idf:
                    best_idf = sc
            idf_score = best_idf

            emb_score = 0.0
            emb_matched = (
                q_emb is not None
                and e.key_matrix is not None
                and e.key_matrix.shape[1] == q_emb.shape[1]
            )
            if emb_matched:
                sim_mat = q_emb @ e.key_matrix.T
                emb_score = float(np.mean(np.max(sim_mat, axis=1)))
                emb_score = max(0.0, emb_score)

            if emb_matched:
                ew = self.config.emb_weight
                base = (1.0 - ew) * idf_score + ew * emb_score
            else:
                base = idf_score

            nov = self._novelty_scale(e, open_set)
            raw = base * nov

            tb = 0.0
            if self.config.time_bonus > 0.0 and ts_span > 1e-9:
                tb = self.config.time_bonus * ((e.timestamp - ts_min) / ts_span)

            raw_scores.append(raw)
            cand_rows.append(
                RouteCandidate(
                    mem_id=e.mem_id,
                    raw_score=raw,
                    effective_score=raw + tb,
                    z_score=0.0,
                    idf_score=idf_score,
                    emb_score=emb_score,
                    novelty_scale=nov,
                    time_bonus=tb,
                    source=e.source,
                )
            )

        n_zero = total_n - len(raw_scores)
        if n_zero > 0:
            full_scores = np.zeros(total_n, dtype=np.float64)
            if raw_scores:
                full_scores[: len(raw_scores)] = raw_scores
            sorted_desc = np.sort(full_scores)[::-1]
        else:
            sorted_desc = np.sort(np.array(raw_scores, dtype=np.float64))[::-1]
        median_s = float(np.median(sorted_desc))
        # Background-only Z-score stats: exclude up to top_k highest scores when N >= 4
        # so multi-file matches in small banks do not inflate std and self-suppress.
        bg_skip = (
            min(max(1, self.config.top_k), len(sorted_desc) - 2)
            if len(sorted_desc) >= 4
            else 0
        )
        bg = sorted_desc[bg_skip:]
        mean_s = float(np.mean(bg))
        std_s = max(float(np.std(bg)), 0.015)
        # At large bank sizes (N >= 100), thousands of zero-score non-matching experts
        # dilute full-bank mean/std toward 0, inflating random common-word collisions.
        # Guard by also checking the active matched-candidate distribution when available.
        if total_n >= 100 and len(raw_scores) >= max(4, self.config.top_k + 2):
            m_desc = np.sort(np.array(raw_scores, dtype=np.float64))[::-1]
            m_bg = m_desc[min(max(1, self.config.top_k), len(m_desc) - 2) :]
            mean_s = max(mean_s, float(np.mean(m_bg)))
            std_s = max(std_s, float(np.std(m_bg)))
        z0 = self._dynamic_z0(total_n)

        for c in cand_rows:
            c.z_score = (c.raw_score - mean_s) / std_s

        # Sort by effective_score descending
        cand_rows.sort(key=lambda c: (c.effective_score, c.raw_score), reverse=True)
        entry_map = {e.mem_id: e for e in score_entries}

        # Scale raw-score floor gently with log10(N) for large banks (N > 10)
        # to suppress birthday-paradox common-token collisions while leaving
        # small banks (N <= 10) completely unchanged.
        eff_min_raw = self.config.min_raw + (
            0.025 * math.log10(total_n / 10.0) if total_n > 10 else 0.0
        )

        # Filter by dynamic z0, eff_min_raw, min_margin (with Hysteresis bonus for active_ids)
        active_set = set(state.active_ids) if state is not None else set()
        passing: list[RouteCandidate] = []
        for c in cand_rows:
            is_active = c.mem_id in active_set
            eff_z = c.z_score + (self.config.hyst_z if is_active else 0.0)
            passed_z = eff_z >= z0 or (total_n <= 2 and c.raw_score >= eff_min_raw)
            passed_raw = c.raw_score >= eff_min_raw
            passed_margin = (
                (c.raw_score - median_s) >= self.config.min_margin
                or total_n <= 1
            )
            if passed_z and passed_raw and passed_margin:
                passing.append(c)

        # Asymmetric Switch Hysteresis for top-1 stability
        if (
            state is not None
            and state.active_ids
            and passing
            and passing[0].mem_id not in active_set
        ):
            top_cand = passing[0]
            best_active = next((c for c in passing if c.mem_id in active_set), None)
            if best_active is not None:
                if (
                    top_cand.effective_score - best_active.effective_score
                ) < self.config.switch_margin:
                    passing.remove(best_active)
                    passing.insert(0, best_active)
                    best_active.hysteresis_kept = True

        # Select top_k with Secondary Ratio Guard + Routing MMR Gate
        selected: list[RouteCandidate] = []
        for c in passing:
            if len(selected) >= self.config.top_k:
                break
            if selected and self.config.secondary_ratio > 0.0:
                if c.raw_score < selected[0].raw_score * self.config.secondary_ratio:
                    continue
            if self.config.mmr_overlap > 0.0 and selected:
                rejected_by = None
                for prev in selected:
                    ov = self._idf_pair_overlap(
                        entry_map[c.mem_id], entry_map[prev.mem_id]
                    )
                    if ov >= self.config.mmr_overlap:
                        rejected_by = prev.mem_id
                        break
                if rejected_by is not None:
                    c.mmr_rejected_by = rejected_by
                    continue
            c.selected = True
            selected.append(c)

        selected_ids = [c.mem_id for c in selected]
        abstained = len(selected_ids) == 0

        # Update decode hysteresis state with empty-step grace period (exp41)
        if state is not None:
            if selected_ids:
                state.active_ids = list(selected_ids)
                state.active_raw_scores = {c.mem_id: c.raw_score for c in selected}
                state.empty_streak = 0
            else:
                state.empty_streak += 1
                if state.empty_streak > self.config.grace_steps:
                    state.active_ids.clear()
                    state.active_raw_scores.clear()

        return RouteDecision(
            selected_ids=selected_ids,
            abstained=abstained,
            z_threshold=z0,
            median_score=median_s,
            candidates=cand_rows,
        )
