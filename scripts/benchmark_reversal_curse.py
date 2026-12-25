#!/usr/bin/env python3
"""Reproducible Reversal Curse (A -> B vs B -> A) benchmark using yoroxi-mokv's
built-in TransformersMoKVEngine.

Stores 30 forward-only bilingual facts ("A is/discovered B", 20 EN + 10 JA) once
in int4 .mokv with ZERO "B is A" data augmentation, then evaluates both forward
queries (given A, recall B) and reverse queries (given B, recall A).

Usage:
    python scripts/benchmark_reversal_curse.py --model google/gemma-4-E2B-it
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from mokv.engine import TransformersMoKVEngine
from mokv.format import QuantFormat
from mokv.router import MoKVRouterConfig

FACTS = [
    ("EN", "Aurelia-9", "Veridite", "Deep-sea probe Aurelia-9 discovered the rare mineral Veridite.",
     "What rare mineral did deep-sea probe Aurelia-9 discover?", "Which deep-sea probe discovered the rare mineral Veridite?"),
    ("EN", "Borealis-4", "Cryolite-X", "Arctic vessel Borealis-4 synthesized the compound Cryolite-X.",
     "What compound did arctic vessel Borealis-4 synthesize?", "Which arctic vessel synthesized the compound Cryolite-X?"),
    ("EN", "Calypso-7", "Thalassite", "Submersible Calypso-7 recovered the crystal Thalassite.",
     "What crystal did submersible Calypso-7 recover?", "Which submersible recovered the crystal Thalassite?"),
    ("EN", "Draco-12", "Pyroclast-9", "Volcano rover Draco-12 sampled the isotope Pyroclast-9.",
     "What isotope did volcano rover Draco-12 sample?", "Which volcano rover sampled the isotope Pyroclast-9?"),
    ("EN", "Eos-3", "Lumenite", "Orbital probe Eos-3 detected the alloy Lumenite.",
     "What alloy did orbital probe Eos-3 detect?", "Which orbital probe detected the alloy Lumenite?"),
    ("EN", "Freyja-8", "Glaciolith", "Polar drill Freyja-8 extracted the core mineral Glaciolith.",
     "What core mineral did polar drill Freyja-8 extract?", "Which polar drill extracted the core mineral Glaciolith?"),
    ("EN", "Gaea-11", "Aetherite", "Trench crawler Gaea-11 logged the deposit Aetherite.",
     "What deposit did trench crawler Gaea-11 log?", "Which trench crawler logged the deposit Aetherite?"),
    ("EN", "Hyperion-5", "Selenite-K", "Lunar lander Hyperion-5 isolated the salt Selenite-K.",
     "What salt did lunar lander Hyperion-5 isolate?", "Which lunar lander isolated the salt Selenite-K?"),
    ("EN", "Icarus-2", "Obsidior", "Solar probe Icarus-2 measured the dust grain Obsidior.",
     "What dust grain did solar probe Icarus-2 measure?", "Which solar probe measured the dust grain Obsidior?"),
    ("EN", "Juno-6", "Zephyrite", "Balloon sonde Juno-6 captured the aerosol Zephyrite.",
     "What aerosol did balloon sonde Juno-6 capture?", "Which balloon sonde captured the aerosol Zephyrite?"),
    ("EN", "Henrik Lindholm", "MA-7741", "Cartographer Henrik Lindholm archived the astrolabe under catalog MA-7741.",
     "Under what catalog did cartographer Henrik Lindholm archive the astrolabe?", "Which cartographer archived the astrolabe under catalog MA-7741?"),
    ("EN", "Clara Voss", "MA-8102", "Historian Clara Voss indexed the sextant under catalog MA-8102.",
     "Under what catalog did historian Clara Voss index the sextant?", "Which historian indexed the sextant under catalog MA-8102?"),
    ("EN", "Mateo Silva", "MA-3319", "Curator Mateo Silva cataloged the chronometer under code MA-3319.",
     "Under what code did curator Mateo Silva catalog the chronometer?", "Which curator cataloged the chronometer under code MA-3319?"),
    ("EN", "Nadia Kouri", "MA-4490", "Archivist Nadia Kouri registered the compass under code MA-4490.",
     "Under what code did archivist Nadia Kouri register the compass?", "Which archivist registered the compass under code MA-4490?"),
    ("EN", "Soren Bakke", "MA-5523", "Explorer Soren Bakke labeled the logbook under code MA-5523.",
     "Under what code did explorer Soren Bakke label the logbook?", "Which explorer labeled the logbook under code MA-5523?"),
    ("EN", "Cobalt-Delta", "Kestrel Labs", "Battery project Cobalt-Delta was developed by Kestrel Labs.",
     "Which company developed battery project Cobalt-Delta?", "Which battery project was developed by Kestrel Labs?"),
    ("EN", "AmberCell-77", "Helios Ionics", "Battery project AmberCell-77 was developed by Helios Ionics.",
     "Which company developed battery project AmberCell-77?", "Which battery project was developed by Helios Ionics?"),
    ("EN", "VoltCore-9", "Nordic Grid", "Battery project VoltCore-9 was developed by Nordic Grid.",
     "Which company developed battery project VoltCore-9?", "Which battery project was developed by Nordic Grid?"),
    ("EN", "Stratos-3", "Aether Power", "Battery project Stratos-3 was developed by Aether Power.",
     "Which company developed battery project Stratos-3?", "Which battery project was developed by Aether Power?"),
    ("EN", "PulseCell-14", "Kyoto Energy", "Battery project PulseCell-14 was developed by Kyoto Energy.",
     "Which company developed battery project PulseCell-14?", "Which battery project was developed by Kyoto Energy?"),
    ("JA", "ミライ7号", "クリオフェリン", "惑星探査機ミライ7号は未知の化合物「クリオフェリン」を検出した。",
     "惑星探査機ミライ7号が検出した化合物は何ですか？", "化合物「クリオフェリン」を検出した惑星探査機は何ですか？"),
    ("JA", "ハヤブサ9号", "ヘリオシン", "惑星探査機ハヤブサ9号は未知の化合物「ヘリオシン」を検出した。",
     "惑星探査機ハヤブサ9号が検出した化合物は何ですか？", "化合物「ヘリオシン」を検出した惑星探査機は何ですか？"),
    ("JA", "アカツキ4号", "メタノライト", "惑星探査機アカツキ4号は未知の化合物「メタノライト」を検出した。",
     "惑星探査機アカツキ4号が検出した化合物は何ですか？", "化合物「メタノライト」を検出した惑星探査機は何ですか？"),
    ("JA", "スバル6号", "アルゴナイト", "惑星探査機スバル6号は未知の化合物「アルゴナイト」を検出した。",
     "惑星探査機スバル6号が検出した化合物は何ですか？", "化合物「アルゴナイト」を検出した惑星探査機は何ですか？"),
    ("JA", "ツバサ3号", "ネオシラン", "惑星探査機ツバサ3号は未知の化合物「ネオシラン」を検出した。",
     "惑星探査機ツバサ3号が検出した化合物は何ですか？", "化合物「ネオシラン」を検出した惑星探査機は何ですか？"),
    ("JA", "カグヤ8号", "ニトロゲンX", "惑星探査機カグヤ8号は未知の化合物「ニトロゲンX」を検出した。",
     "惑星探査機カグヤ8号が検出した化合物は何ですか？", "化合物「ニトロゲンX」を検出した惑星探査機は何ですか？"),
    ("JA", "ヒカリ5号", "ブライン塩9", "惑星探査機ヒカリ5号は未知の化合物「ブライン塩9」を検出した。",
     "惑星探査機ヒカリ5号が検出した化合物は何ですか？", "化合物「ブライン塩9」を検出した惑星探査機は何ですか？"),
    ("JA", "ソラ2号", "バサルトK", "惑星探査機ソラ2号は未知の化合物「バサルトK」を検出した。",
     "惑星探査機ソラ2号が検出した化合物は何ですか？", "化合物「バサルトK」を検出した惑星探査機は何ですか？"),
    ("JA", "ホシ10号", "スルファリン", "惑星探査機ホシ10号は未知の化合物「スルファリン」を検出した。",
     "惑星探査機ホシ10号が検出した化合物は何ですか？", "化合物「スルファリン」を検出した惑星探査機は何ですか？"),
    ("JA", "カゼ11号", "フロスト7", "惑星探査機カゼ11号は未知の化合物「フロスト7」を検出した。",
     "惑星探査機カゼ11号が検出した化合物は何ですか？", "化合物「フロスト7」を検出した惑星探査機は何ですか？"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="mokv_rev_"))
    try:
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "store",
            quant_format=QuantFormat.INT4_G32,
            router_config=MoKVRouterConfig(top_k=1, content_token_filter=True),
        )
        for i, (_, _a, _b, sent, _, _) in enumerate(FACTS):
            eng.remember(sent, source=f"fact_{i:02d}", namespace="rev", chunk=False)

        rows = []
        for cond, mode in (("no_memory", "off"), ("mokv_int4_top1", "auto")):
            fwd_ok = rev_ok = fwd_en = rev_en = fwd_ja = rev_ja = 0
            samples = []
            for idx, (lang, a, b, sent, qf, qr) in enumerate(FACTS):
                rf = eng.generate([{"role": "user", "content": f"Answer concisely: {qf}"}], max_tokens=24, temperature=0.0, mokv_mode=mode, namespace="rev")
                rr = eng.generate([{"role": "user", "content": f"Answer concisely: {qr}"}], max_tokens=24, temperature=0.0, mokv_mode=mode, namespace="rev")
                ok_f = b.lower() in rf.text.lower()
                ok_r = a.lower() in rr.text.lower()
                fwd_ok += int(ok_f)
                rev_ok += int(ok_r)
                if lang == "EN":
                    fwd_en += int(ok_f)
                    rev_en += int(ok_r)
                else:
                    fwd_ja += int(ok_f)
                    rev_ja += int(ok_r)
                if idx in (0, 20):
                    samples.append({
                        "stored": sent,
                        "forward_q": qf, "forward_out": rf.text.strip(), "forward_ok": ok_f,
                        "reverse_q": qr, "reverse_out": rr.text.strip(), "reverse_ok": ok_r,
                    })
            rec = {
                "condition": cond,
                "forward": f"{fwd_ok}/30 (EN {fwd_en}/20, JA {fwd_ja}/10)",
                "reverse": f"{rev_ok}/30 (EN {rev_en}/20, JA {rev_ja}/10)",
                "samples": samples,
            }
            print(json.dumps(rec, ensure_ascii=False))
            rows.append(rec)
        if args.output:
            Path(args.output).write_text(
                json.dumps({"benchmark": "reversal_curse_30facts", "model": args.model, "results": rows}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
