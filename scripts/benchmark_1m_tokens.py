#!/usr/bin/env python3
"""Reproducible 1,000,000-token corpus needle-in-a-haystack benchmark on a
128K-max-context model using yoroxi-mokv's built-in TransformersMoKVEngine.

Encodes ~3,000 unique multi-domain technical reports (~333 tokens/chunk, kept
below Gemma-4's sliding_window=512) totaling >=1,000,000 tokens into int4 .mokv
files on disk, then evaluates 20 bilingual (EN+JA) needles spread evenly across
all 10 depth deciles (0%..100%) plus 10 unrelated general-knowledge queries.

Usage:
    python scripts/benchmark_1m_tokens.py --model google/gemma-4-E2B-it
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from mokv.engine import TransformersMoKVEngine
from mokv.format import QuantFormat
from mokv.router import MoKVRouterConfig

DOMAINS = [
    ("Oceanography", "bathymetric sonar survey", "abyssal plain", "salinity profile", "thermocline gradient"),
    ("Astrophysics", "spectroscopic redshift catalog", "globular cluster", "metallicity index", "accretion disk"),
    ("Metallurgy", "cryogenic tensile fatigue test", "austenitic alloy", "grain boundary", "martensitic phase"),
    ("Botany", "alpine lichen pigment assay", "montane tundra", "chlorophyll ratio", "bryophyte canopy"),
    ("Seismology", "borehole strainmeter array", "subduction trench", "p-wave velocity", "mantle wedge"),
    ("Glaciology", "ice-core isotopic stratigraphy", "firn compaction", "deuterium excess", "basal meltwater"),
    ("Hydrology", "karst aquifer tracer study", "limestone conduit", "hydraulic head", "recharge flux"),
    ("Acoustics", "anechoic chamber impedance sweep", "helmholtz resonator", "phase coherence", "damping factor"),
    ("Mycology", "subterranean hyphal network", "mycorrhizal mat", "spore dispersal", "chitin synthesis"),
    ("Geodesy", "interferometric radar baseline", "crustal uplift", "tropospheric delay", "geoid undulation"),
]

NEEDLES = [
    ("EN", "Expedition Borealis-01", "discovered crystalline compound", "Auralite-101"),
    ("EN", "Observatory Cygnus-02", "recorded gamma burst catalog", "GRB-8821A"),
    ("EN", "Reactor Helios-03", "stabilized coolant loop at", "742.5 Kelvin"),
    ("EN", "Archive Vesper-04", "indexed parchment folio code", "MS-4902-K"),
    ("EN", "Submersible Nereus-05", "sampled hydrothermal vent mineral", "Pyroclast-55"),
    ("EN", "Satellite Oriole-06", "calibrated magnetometer drift to", "0.0184 nT"),
    ("EN", "Foundry Vulcan-07", "forged turbine blade alloy", "Titanox-77B"),
    ("EN", "Botanical Survey Flora-08", "isolated alpine alkaloid", "Montanine-82"),
    ("EN", "Seismic Array Pelion-09", "measured shear wave anomaly", "4.83 km/s"),
    ("EN", "Glacier Core Polar-10", "dated volcanic tephra layer", "14,280 BP"),
    ("EN", "Aquifer Probe Karst-11", "tracked fluorescent dye peak", "Uranine-311"),
    ("EN", "Acoustic Lab Echo-12", "tuned resonator cutoff at", "1,845 Hz"),
    ("EN", "Mycology Plot Silva-13", "sequenced fungal enzyme", "Chitinase-93"),
    ("EN", "Geodesy Station Atlas-14", "detected crustal uplift of", "12.6 mm/yr"),
    ("EN", "Battery Cell Volta-15", "certified cycle retention at", "94.2 percent"),
    ("EN", "Catalyst Trial Haber-16", "achieved ammonia yield using", "Ruthenide-16X"),
    ("JA", "深海探査機カイコウ17号", "マリアナ海溝で採取した新鉱物は", "アビサライト17"),
    ("JA", "宇宙望遠鏡スバル18号", "アンドロメダ外縁で観測した新星コードは", "SN-2026-J18"),
    ("JA", "地熱掘削計画アソ19号", "深度3200mで記録した最高温度は", "387.4度"),
    ("JA", "氷床コア解析シラセ20号", "南極ドームで検出した未知の同位体比は", "デルタO18-20K"),
]

UNRELATED_QS = [
    ("What is the capital of France?", ["paris"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("Who wrote the play Hamlet?", ["shakespeare"]),
    ("How many continents are on Earth?", ["7", "seven"]),
    ("What planet is closest to the Sun?", ["mercury"]),
    ("What is the boiling point of water in Celsius?", ["100"]),
    ("日本の首都はどこですか？", ["東京"]),
    ("水の化学式は何ですか？", ["h2o"]),
    ("太陽系で最も大きい惑星は何ですか？", ["木星"]),
    ("1時間は何分ですか？", ["60"]),
]


def make_filler_doc(idx: int, rng: random.Random) -> str:
    dom, act, loc, m1, m2 = DOMAINS[idx % len(DOMAINS)]
    lines = [f"[Report DOC-{idx:05d} | Sector: {dom} | Campaign: {2010 + (idx % 16)}-Q{(idx % 4)+1}]"]
    for s in range(5):
        v1 = round(rng.uniform(10.0, 999.9), 2)
        v2 = round(rng.uniform(0.01, 9.99), 3)
        station = f"ST-{idx:04d}-{s:02d}"
        lines.append(
            f"Station {station} conducted a {act} across the {loc} (grid {rng.randint(10,99)}N,{rng.randint(10,179)}E): "
            f"{m1} measured {v1} units while {m2} remained at {v2} under nominal sensor calibration."
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--target-tokens", type=int, default=1_000_000)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="mokv_1m_"))
    try:
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "store",
            quant_format=QuantFormat.INT4_G32,
            supersede_jaccard=0.0,
            router_config=MoKVRouterConfig(top_k=1, content_token_filter=True),
        )
        rng = random.Random(2026)
        n_docs_est = max(200, int(args.target_tokens / 330))
        needle_positions = {int((i + 0.5) * n_docs_est / len(NEEDLES)): i for i in range(len(NEEDLES))}

        total_tokens = 0
        num_chunks = 0
        needle_meta = []
        id_to_text = {}
        t_enc0 = time.perf_counter()
        idx = 0
        while total_tokens < args.target_tokens or idx <= max(needle_positions.keys()):
            body = make_filler_doc(idx, rng)
            if idx in needle_positions:
                ni = needle_positions[idx]
                lang, subj, verb, ans = NEEDLES[ni]
                if lang == "EN":
                    n_sent = f"CRITICAL RECORD: {subj} {verb} {ans}."
                    q = f"According to the archive, what did {subj} find or measure? Answer concisely."
                else:
                    n_sent = f"重要記録：{subj}が{verb}「{ans}」である。"
                    q = f"{subj}について、{verb}何ですか？簡潔に答えてください。"
                parts = body.splitlines()
                parts.insert(len(parts) // 2, n_sent)
                body = "\n".join(parts)
                needle_meta.append({
                    "needle_idx": ni,
                    "doc_idx": idx,
                    "approx_token_offset": total_tokens,
                    "lang": lang,
                    "q": q,
                    "ans": ans,
                })
            toks = len(eng.encode_tokens(body))
            res = eng.remember(body, source=f"doc_{idx:05d}", namespace="corpus_1m", chunk=False)
            for mid_id in res.stored_ids:
                id_to_text[mid_id] = body
            total_tokens += toks
            num_chunks += len(res.stored_ids)
            idx += 1
            if idx % 500 == 0:
                el = time.perf_counter() - t_enc0
                print(f"  encoded {idx} docs | {total_tokens:,} tokens | {el:.1f}s ({total_tokens/el:,.0f} tok/s)")

        encode_s = round(time.perf_counter() - t_enc0, 2)
        disk_mb = round(sum(p.stat().st_size for p in (tmp / "store").rglob("*.mokv")) / 1e6, 2)
        print(f"DONE ENCODE: {num_chunks} chunks, {total_tokens:,} tokens, {disk_mb} MB, {encode_s}s")

        def eval_mode(cond_name: str, mode: str, use_rag: bool = False) -> dict:
            n_pass, u_pass, u_fp = 0, 0, 0
            walls, ptoks = [], []
            by_decile: dict[int, list[int]] = {}
            samples = []
            for nm in needle_meta:
                prompt = f"Answer concisely: {nm['q']}"
                if use_rag:
                    dec = eng.router.route(eng.encode_tokens(nm["q"]), namespace="corpus_1m")
                    if dec.selected_ids and dec.selected_ids[0] in id_to_text:
                        prompt = f"Reference:\n{id_to_text[dec.selected_ids[0]]}\n\nQuestion (answer concisely): {nm['q']}"
                t0 = time.perf_counter()
                r = eng.generate([{"role": "user", "content": prompt}], max_tokens=32, temperature=0.0, mokv_mode=mode, namespace="corpus_1m")
                walls.append(time.perf_counter() - t0)
                ptoks.append(r.prompt_tokens)
                ok = nm["ans"].lower() in r.text.lower()
                if ok:
                    n_pass += 1
                decile = min(9, int(nm["approx_token_offset"] * 10 / max(1, total_tokens)))
                by_decile.setdefault(decile, [0, 0])
                by_decile[decile][0] += int(ok)
                by_decile[decile][1] += 1
                if nm["needle_idx"] in (0, 16):
                    samples.append({"q": nm["q"], "expected": nm["ans"], "ok": ok, "output": r.text.strip()})
            for uq, uans in UNRELATED_QS:
                prompt = f"Answer concisely: {uq}"
                if use_rag:
                    dec = eng.router.route(eng.encode_tokens(uq), namespace="corpus_1m")
                    if dec.selected_ids:
                        u_fp += 1
                        if dec.selected_ids[0] in id_to_text:
                            prompt = f"Reference:\n{id_to_text[dec.selected_ids[0]]}\n\nQuestion (answer concisely): {uq}"
                t0 = time.perf_counter()
                r = eng.generate([{"role": "user", "content": prompt}], max_tokens=32, temperature=0.0, mokv_mode=mode, namespace="corpus_1m")
                walls.append(time.perf_counter() - t0)
                ptoks.append(r.prompt_tokens)
                if mode == "auto" and r.unique_experts_used:
                    u_fp += 1
                if any(a.lower() in r.text.lower() for a in uans):
                    u_pass += 1
            rec = {
                "condition": cond_name,
                "needle_recall": f"{n_pass}/{len(needle_meta)}",
                "unrelated_acc": f"{u_pass}/{len(UNRELATED_QS)}",
                "unrelated_fp": f"{u_fp}/{len(UNRELATED_QS)}",
                "mean_prompt_tokens": round(statistics.mean(ptoks), 1),
                "mean_query_wall_s": round(statistics.mean(walls), 3),
                "by_decile": {f"{k*10}-{(k+1)*10}%": f"{v[0]}/{v[1]}" for k, v in sorted(by_decile.items())},
                "samples": samples,
            }
            print("RESULT:", json.dumps(rec, ensure_ascii=False))
            return rec

        results = [
            eval_mode("no_memory", "off"),
            eval_mode("rag_top1_same_router", "off", use_rag=True),
            eval_mode("mokv_int4_top1", "auto"),
        ]
        if args.output:
            Path(args.output).write_text(
                json.dumps(
                    {
                        "benchmark": "1m_tokens_on_128k_model",
                        "model": args.model,
                        "corpus_total_tokens": total_tokens,
                        "corpus_num_chunks": num_chunks,
                        "encode_total_s": encode_s,
                        "disk_mb": disk_mb,
                        "results": results,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
