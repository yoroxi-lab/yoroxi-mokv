"""Benchmark MoKVRouter scaling across N = 12, 100, 1,000, and 10,000 experts.

Measures Recall@1, Recall@2, version-overwrite stale co-activation, unrelated
false-positive rate, and p50/p95 per-step routing latency (zero GPU required).
"""

from __future__ import annotations

import random
import time

from mokv.router import MoKVRouter, MoKVRouterConfig


def run_benchmark() -> None:
    rng = random.Random(42)
    common_pool = list(range(100, 1100))
    domain_pools = [list(range(2000 + d * 3000, 2000 + (d + 1) * 3000)) for d in range(10)]

    needles = []
    for i in range(10):
        rare = [35000 + i * 20 + k for k in range(8)]
        bg = rng.sample(common_pool, 24)
        needles.append((f"needle_{i}", bg[:12] + rare + bg[12:], rng.sample(common_pool, 8) + rare[:5]))

    v_shared = [40000 + k for k in range(7)]
    v_bg = rng.sample(common_pool, 20)
    v1_doc = v_bg + v_shared + [40098]
    v2_doc = v_bg + v_shared + [40099]
    v_query = rng.sample(common_pool, 6) + v_shared[:5]

    unrelated_queries = [
        rng.sample(common_pool, 10) + [45000 + i * 10 + k for k in range(4)] for i in range(20)
    ]
    distractors = [
        (f"dist_{i}", rng.sample(common_pool, 18) + rng.sample(domain_pools[i % 10], 14))
        for i in range(10000)
    ]

    cfg = MoKVRouterConfig(
        top_k=2, mmr_overlap=0.60, time_bonus=0.04, min_hits=2, content_token_filter=False
    )

    print("N      | R@1    | R@2    | v2_hit | v1_coact | Unrel FP | p50 (ms) | p95 (ms)")
    print("-------+--------+--------+--------+----------+----------+----------+---------")
    for n_target in (12, 100, 1000, 10000):
        router = MoKVRouter(config=cfg)
        ts = 1.0
        for eid, doc in distractors[: max(0, n_target - 12)]:
            router.add_expert(eid, doc, timestamp=ts)
            ts += 1.0
        for eid, doc, _ in needles:
            router.add_expert(eid, doc, timestamp=ts)
            ts += 1.0
        router.add_expert("ver_v1", v1_doc, timestamp=ts)
        ts += 1.0
        router.add_expert("ver_v2", v2_doc, timestamp=ts)
        ts += 1.0

        r1 = r2 = fp = 0
        lat_ms: list[float] = []
        for eid, _, q in needles:
            t0 = time.perf_counter()
            dec = router.route(q)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if dec.selected_ids and dec.selected_ids[0] == eid:
                r1 += 1
            if eid in dec.selected_ids:
                r2 += 1
        v_dec = router.route(v_query)
        for q in unrelated_queries:
            t0 = time.perf_counter()
            dec = router.route(q)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if dec.selected_ids:
                fp += 1
        lat_ms.sort()
        p50 = lat_ms[len(lat_ms) // 2]
        p95 = lat_ms[int(len(lat_ms) * 0.95)]
        print(
            f"{len(router):6d} | {r1:2d}/10  | {r2:2d}/10  | "
            f"{str('ver_v2' in v_dec.selected_ids):6s} | {str('ver_v1' in v_dec.selected_ids):8s} | "
            f"{fp:2d}/20    | {p50:8.3f} | {p95:7.3f}"
        )


if __name__ == "__main__":
    run_benchmark()
