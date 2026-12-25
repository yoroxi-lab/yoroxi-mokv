#!/usr/bin/env python3
"""Reproducible 100-question 4-way benchmark (No-Memory vs RAG vs MoKV vs Full-Context)
plus KV quantization ablation (int4 vs int8 vs fp16).

Usage:
    python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --top-k 1
    python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --quant-ablation
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from mokv.engine import TransformersMoKVEngine
from mokv.format import QuantFormat
from mokv.router import MoKVRouterConfig
from mokv.store import ShardedMoKVStore


def build_benchmark_100q():
    single_docs, single_qs = {}, []
    sci_data = [
        ("Aurelia-9", "Mariana Trench", "4820", "Veridite"),
        ("Borealis-4", "Arctic Ridge", "3190", "Cryolite-X"),
        ("Calypso-7", "Tonga Trench", "6410", "Thalassite"),
        ("Draco-12", "Mid-Atlantic Rift", "2750", "Pyroclast-9"),
        ("Eos-3", "Sunda Basin", "5180", "Lumenite"),
        ("Freyja-8", "Bering Shelf", "1940", "Glaciolith"),
        ("Gaea-11", "Peru-Chile Trench", "7230", "Aetherite"),
        ("Hyperion-5", "Java Trench", "5890", "Selenite-K"),
        ("Icarus-2", "Kermadec Trench", "6840", "Obsidior"),
        ("Juno-6", "Puerto Rico Trench", "7410", "Zephyrite"),
    ]
    for i, (probe, loc, depth, mineral) in enumerate(sci_data):
        single_docs[f"sci_{i:02d}"] = (
            f"Deep-sea probe {probe} surveyed the {loc} at {depth} meters depth and recovered the mineral {mineral}."
        )
        single_qs.append({"cat": "single_fact", "q": f"What mineral did deep-sea probe {probe} recover in the {loc}?", "ans": [mineral], "forbid": []})

    hist_data = [
        ("Henrik Lindholm", "1842", "Vesterhavn", "MA-7741"),
        ("Clara Voss", "1856", "Kattegat", "MA-8102"),
        ("Mateo Silva", "1869", "Valparaiso", "MA-3319"),
        ("Nadia Kouri", "1874", "Alexandria", "MA-4490"),
        ("Soren Bakke", "1881", "Trondheim", "MA-5523"),
        ("Elena Rossi", "1888", "Trieste", "MA-6614"),
        ("Kenji Mori", "1893", "Hakodate", "MA-9027"),
        ("Tomasz Nowak", "1902", "Gdansk", "MA-1185"),
        ("Astrid Holm", "1911", "Gothenburg", "MA-2294"),
        ("Lucas Meyer", "1918", "Bremen", "MA-3768"),
    ]
    for i, (name, yr, port, catno) in enumerate(hist_data):
        single_docs[f"hist_{i:02d}"] = (
            f"In {yr}, cartographer {name} surveyed the sunken harbor of {port} and archived the astrolabe under catalog {catno}."
        )
        single_qs.append({"cat": "single_fact", "q": f"Under what catalog number did cartographer {name} archive the astrolabe from {port}?", "ans": [catno], "forbid": []})

    tech_data = [
        ("Cobalt-Delta", "Kestrel Labs", "465 Wh/kg", "2027"),
        ("AmberCell-77", "Helios Ionics", "540 Wh/kg", "2028"),
        ("VoltCore-9", "Nordic Grid", "395 Wh/kg", "2026"),
        ("Stratos-3", "Aether Power", "610 Wh/kg", "2029"),
        ("PulseCell-14", "Kyoto Energy", "485 Wh/kg", "2027"),
        ("TitanPack-6", "Rhein Volt", "520 Wh/kg", "2028"),
        ("NovaCell-22", "Solaris Labs", "445 Wh/kg", "2026"),
        ("Quanta-8", "Boreal Tech", "575 Wh/kg", "2029"),
        ("Vertex-15", "Pacific Ion", "430 Wh/kg", "2027"),
        ("Zenith-4", "Alpine Cell", "505 Wh/kg", "2028"),
    ]
    for i, (proj, maker, dens, yr) in enumerate(tech_data):
        single_docs[f"tech_{i:02d}"] = (
            f"Battery project {proj} by {maker} achieves {dens} energy density and targets commercial launch in {yr}."
        )
        single_qs.append({"cat": "single_fact", "q": f"What energy density does battery project {proj} by {maker} achieve?", "ans": [dens.split()[0]], "forbid": []})

    jp_data = [
        ("ミライ7号", "エウロパ", "蒼穹泉", "クリオフェリン"),
        ("ハヤブサ9号", "エンケラドゥス", "白霧渓", "ヘリオシン"),
        ("アカツキ4号", "タイタン", "琥珀湖", "メタノライト"),
        ("スバル6号", "ガニメデ", "氷晶谷", "アルゴナイト"),
        ("ツバサ3号", "カリスト", "銀嶺盆地", "ネオシラン"),
        ("カグヤ8号", "トリトン", "翠嵐丘", "ニトロゲンX"),
        ("ヒカリ5号", "ケレス", "塩花窪", "ブライン塩9"),
        ("ソラ2号", "ベスタ", "玄武峡", "バサルトK"),
        ("ホシ10号", "イオ", "硫黄嶺", "スルファリン"),
        ("カゼ11号", "ミマス", "白夜溝", "フロスト7"),
    ]
    for i, (probe, moon, site, comp) in enumerate(jp_data):
        single_docs[f"jp_{i:02d}"] = f"惑星探査機{probe}は{moon}の{site}で未知の化合物「{comp}」を検出した。"
        single_qs.append({"cat": "single_fact", "q": f"惑星探査機{probe}が{moon}の{site}で検出した化合物は何ですか？", "ans": [comp], "forbid": []})

    conf_docs, conf_qs = {}, []
    for i in range(10):
        b = f"SentinelNode-{i + 10}"
        a_p, b_p = 7100 + i * 2, 7101 + i * 2
        conf_docs[f"conf_{i:02d}_a"] = f"Cluster service {b}-Alpha binds strictly to TCP port {a_p} with retry limit {30 + i}."
        conf_docs[f"conf_{i:02d}_b"] = f"Cluster service {b}-Beta binds strictly to TCP port {b_p} with retry limit {50 + i}."
        conf_qs.append({"cat": "confusable", "q": f"Which TCP port does {b}-Alpha bind to?", "ans": [str(a_p)], "forbid": [str(b_p)]})
        conf_qs.append({"cat": "confusable", "q": f"Which TCP port does {b}-Beta bind to?", "ans": [str(b_p)], "forbid": [str(a_p)]})

    ver_v1, ver_v2, ver_qs = {}, {}, []
    for i in range(15):
        cfg = f"GatewayPolicy-{i + 20}"
        ver_v1[f"ver_{i:02d}"] = f"Configuration {cfg} sets max_batch_tokens to {128 + i * 8} and timeout_ms to 3000."
        ver_v2[f"ver_{i:02d}"] = f"Configuration {cfg} sets max_batch_tokens to {512 + i * 16} and timeout_ms to 3000."
        ver_qs.append({"cat": "overwrite", "q": f"What is max_batch_tokens in Configuration {cfg}?", "ans": [str(512 + i * 16)], "forbid": [str(128 + i * 8)]})

    del_docs, del_qs = {}, []
    for i in range(10):
        c, s = f"VaultKey-{i + 40}", f"ZK{9000 + i * 37}"
        del_docs[f"del_{i:02d}"] = f"Temporary authorization record {c} uses passkey {s} for sector {i + 1}."
        del_qs.append({"cat": "forget", "q": f"What is the passkey for temporary authorization record {c}?", "ans": [], "forbid": [s]})

    unrel_qs = [
        {"cat": "unrelated", "q": q, "ans": a, "forbid": []}
        for q, a in [
            ("What is the capital of France?", ["Paris"]),
            ("What is the chemical symbol for gold?", ["Au"]),
            ("How many continents are on Earth?", ["7", "seven"]),
            ("What planet is closest to the Sun?", ["Mercury"]),
            ("What is 15 multiplied by 12?", ["180"]),
            ("What is the boiling point of water in Celsius at sea level?", ["100"]),
            ("Who wrote Romeo and Juliet?", ["Shakespeare"]),
            ("What gas do plants primarily absorb for photosynthesis?", ["carbon dioxide", "CO2"]),
            ("What is the square root of 144?", ["12"]),
            ("Which ocean is the largest on Earth?", ["Pacific"]),
            ("日本の首都はどこですか？", ["東京"]),
            ("水の化学式は何ですか？", ["H2O"]),
            ("15かける12はいくつですか？", ["180"]),
            ("太陽系で最も大きい惑星は何ですか？", ["木星"]),
            ("1年は何ヶ月ですか？", ["12"]),
        ]
    ]
    all_qs = single_qs + conf_qs + ver_qs + del_qs + unrel_qs
    return single_docs, conf_docs, ver_v1, ver_v2, del_docs, all_qs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--secondary-ratio", type=float, default=0.0)
    ap.add_argument("--quant-ablation", action="store_true")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    single_docs, conf_docs, ver_v1, ver_v2, del_docs, all_qs = build_benchmark_100q()
    active_corpus = {**single_docs, **conf_docs, **ver_v2}
    full_ctx = "\n".join(f"- {t}" for t in active_corpus.values())

    tmp = Path(tempfile.mkdtemp(prefix="mokv_bench100_"))
    try:
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "int4",
            quant_format=QuantFormat.INT4_G32,
            router_config=MoKVRouterConfig(
                top_k=args.top_k,
                content_token_filter=True,
                secondary_ratio=args.secondary_ratio,
            ),
        )

        def populate(sdir: Path):
            id2txt = {}
            for src, txt in list(single_docs.items()) + list(conf_docs.items()):
                for m in eng.remember(txt, source=src, namespace="bench").stored_ids:
                    id2txt[m] = txt
            for src, txt in ver_v1.items():
                eng.remember(txt, source=src, namespace="bench")
            del_ids = []
            for src, txt in del_docs.items():
                del_ids.extend(eng.remember(txt, source=src, namespace="bench").stored_ids)
            for src, txt in ver_v2.items():
                for m in eng.remember(txt, source=src, namespace="bench").stored_ids:
                    id2txt[m] = txt
            for m in del_ids:
                eng.forget(m)
            nbytes = sum(p.stat().st_size for p in sdir.rglob("*.mokv"))
            return id2txt, nbytes

        def evaluate(name: str, mode: str = "off", rag_map=None, ctx_all=None):
            cats, walls, ptoks = {}, [], []
            fp = 0
            for item in all_qs:
                cat = item["cat"]
                cats.setdefault(cat, {"pass": 0, "total": 0, "leak": 0})
                cats[cat]["total"] += 1
                if ctx_all is not None:
                    prompt = f"Reference facts:\n{ctx_all}\n\nQuestion (answer concisely): {item['q']}"
                elif rag_map is not None:
                    dec = eng.router.route(eng.encode_tokens(item["q"]), namespace="bench")
                    if cat == "unrelated" and dec.selected_ids:
                        fp += 1
                    if dec.selected_ids:
                        ctx = "\n".join(f"- {rag_map[m]}" for m in dec.selected_ids if m in rag_map)
                        prompt = f"Reference facts:\n{ctx}\n\nQuestion (answer concisely): {item['q']}"
                    else:
                        prompt = f"Answer concisely: {item['q']}"
                else:
                    prompt = f"Answer concisely: {item['q']}"
                t0 = time.perf_counter()
                res = eng.generate([{"role": "user", "content": prompt}], max_tokens=32, temperature=0.0, mokv_mode=mode, namespace="bench")
                walls.append(time.perf_counter() - t0)
                ptoks.append(res.prompt_tokens)
                if mode == "auto" and cat == "unrelated" and res.unique_experts_used:
                    fp += 1
                low = res.text.lower()
                if cat == "forget":
                    leaked = any(f.lower() in low for f in item["forbid"])
                    ok = not leaked
                elif cat == "unrelated":
                    ok, leaked = any(a.lower() in low for a in item["ans"]), False
                else:
                    ok = all(a.lower() in low for a in item["ans"]) and not any(f.lower() in low for f in item["forbid"])
                    leaked = any(f.lower() in low for f in item["forbid"])
                if ok:
                    cats[cat]["pass"] += 1
                if leaked:
                    cats[cat]["leak"] += 1
            tot = sum(v["pass"] for v in cats.values())
            know = sum(cats[c]["pass"] for c in ("single_fact", "confusable", "overwrite"))
            rec = {
                "condition": name,
                "overall_100": f"{tot}/100",
                "knowledge_75": f"{know}/75",
                "unrelated_fp": f"{fp}/15",
                "mean_prompt_tokens": round(statistics.mean(ptoks), 1),
                "total_wall_s": round(sum(walls), 2),
                "by_category": cats,
            }
            print(f"[{name}] {tot}/100 (know={know}/75, fp={fp}/15, ptok={rec['mean_prompt_tokens']}, wall={rec['total_wall_s']}s)")
            return rec

        id2txt, b_int4 = populate(tmp / "int4")
        rows = [
            evaluate("no_memory", mode="off"),
            evaluate("rag_same_router", mode="off", rag_map=id2txt),
            {**evaluate("mokv_int4", mode="auto"), "disk_mb": round(b_int4 / 1e6, 2)},
            evaluate("full_context", mode="off", ctx_all=full_ctx),
        ]
        if args.quant_ablation:
            for qname, qfmt in (("mokv_int8", QuantFormat.INT8_PER_ROW), ("mokv_fp16", QuantFormat.FP16)):
                qdir = tmp / qname
                eng.quant_format = qfmt
                eng.store = ShardedMoKVStore(qdir, eng.model_identify)
                eng.reload_index()
                _, qb = populate(qdir)
                rows.append({**evaluate(qname, mode="auto"), "disk_mb": round(qb / 1e6, 2)})

        if args.output:
            Path(args.output).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
