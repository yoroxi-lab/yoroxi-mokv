#!/usr/bin/env python3
"""Reproducible third-party public dataset evaluation: Stanford SQuAD v1.1 dev
(200 independent Wikipedia paragraphs/questions) comparing:
  1. no_memory            (base LLM, 0 context)
  2. dense_embedding_rag  (sentence-transformers/all-MiniLM-L6-v2 top-1 text RAG)
  3. mokv_router_rag      (MoKVRouter top-1 text RAG)
  4. mokv_<quant>_top1    (MoKV quantized KV experts, +0 prompt tokens, 100% prefix cache)

Usage:
    python scripts/benchmark_squad_v11.py --model google/gemma-4-E2B-it --limit 200
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import string
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from mokv.engine import TransformersMoKVEngine
from mokv.format import QuantFormat
from mokv.router import MoKVRouterConfig

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: list[str]) -> float:
    p_toks = normalize_answer(pred).split()
    best = 0.0
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not p_toks or not g_toks:
            continue
        common = Counter(p_toks) & Counter(g_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / len(p_toks)
        rec = n_same / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def substring_match(pred: str, golds: list[str]) -> bool:
    np_pred = normalize_answer(pred)
    return any(normalize_answer(g) in np_pred for g in golds if normalize_answer(g))


def extract_final_answer(text: str) -> str:
    """Strip reasoning/thinking blocks (Qwen3 <think>...</think>, gpt-oss analysis...assistantfinal)."""
    s = text.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    elif s.startswith("<think>"):
        s = s[len("<think>"):].strip()
    if "assistantfinal" in s:
        s = s.split("assistantfinal", 1)[1].strip()
    elif "<|channel|>final<|message|>" in s:
        s = s.split("<|channel|>final<|message|>", 1)[1].strip()
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--quant", default="int4", choices=["int4", "k8v4", "int8", "fp16"])
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--no-think", action="store_true", help="Append /no_think for Qwen3 thinking models")
    ap.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    qmap = {
        "int4": QuantFormat.INT4_G32,
        "k8v4": QuantFormat.K8V4,
        "int8": QuantFormat.INT8_PER_ROW,
        "fp16": QuantFormat.FP16,
    }
    qfmt = qmap[args.quant]

    tmp = Path(tempfile.mkdtemp(prefix="mokv_squad_"))
    try:
        squad_path = tmp / "dev-v1.1.json"
        urllib.request.urlretrieve(SQUAD_URL, squad_path)
        raw = json.loads(squad_path.read_text(encoding="utf-8"))

        items = []
        for art in raw["data"]:
            title = art["title"]
            for para in art["paragraphs"]:
                ctx = para["context"].strip()
                if len(ctx.split()) > 260 or len(ctx.split()) < 40:
                    continue
                qa = para["qas"][0]
                golds = list({a["text"].strip() for a in qa["answers"] if a["text"].strip()})
                if not golds:
                    continue
                items.append({
                    "id": qa["id"],
                    "title": title,
                    "context": f"[{title}] {ctx}",
                    "question": qa["question"].strip(),
                    "golds": golds,
                })
                if len(items) >= args.limit:
                    break
            if len(items) >= args.limit:
                break

        # 1) Dense Neural Embedding RAG baseline
        etok = AutoTokenizer.from_pretrained(args.embedder)
        emod = AutoModel.from_pretrained(args.embedder).to("cuda:0" if torch.cuda.is_available() else "cpu").eval()
        dev = next(emod.parameters()).device

        def embed_texts(texts: list[str]) -> np.ndarray:
            vecs = []
            for i in range(0, len(texts), 32):
                batch = etok(texts[i:i+32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
                with torch.no_grad():
                    out = emod(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                    vecs.append(pooled.cpu().numpy())
            return np.vstack(vecs)

        doc_vecs = embed_texts([it["context"] for it in items])
        q_vecs = embed_texts([it["question"] for it in items])
        dense_top1 = np.argmax(q_vecs @ doc_vecs.T, axis=1)
        dense_r1 = int(np.sum(dense_top1 == np.arange(len(items))))
        del emod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2) MoKV engine & .mokv ingestion
        eng = TransformersMoKVEngine(
            args.model,
            store_dir=tmp / "store",
            quant_format=qfmt,
            supersede_jaccard=0.0,
            router_config=MoKVRouterConfig(top_k=1, content_token_filter=True),
        )
        t_m0 = time.perf_counter()
        id_to_idx = {}
        for idx, it in enumerate(items):
            r = eng.remember(it["context"], source=f"squad_{idx:03d}", namespace="squad", chunk=False)
            for mid in r.stored_ids:
                id_to_idx[mid] = idx
        mokv_enc_s = round(time.perf_counter() - t_m0, 2)
        disk_mb = round(sum(p.stat().st_size for p in (tmp / "store").rglob("*.mokv")) / 1e6, 2)

        mokv_r1 = sum(
            1 for idx, it in enumerate(items)
            if (dec := eng.router.route(eng.encode_tokens(it["question"]), namespace="squad")).selected_ids
            and id_to_idx.get(dec.selected_ids[0]) == idx
        )

        def eval_cond(name: str, mode: str, retriever: str = "none") -> dict:
            sub_ok, f1s, walls, ptoks, samples = 0, [], [], [], []
            for idx, it in enumerate(items):
                q = it["question"]
                if retriever == "dense":
                    ctx = items[int(dense_top1[idx])]["context"]
                    prompt = f"Reference passage:\n{ctx}\n\nQuestion (answer with ONLY the short answer phrase): {q}"
                elif retriever == "mokv_router":
                    dec = eng.router.route(eng.encode_tokens(q), namespace="squad")
                    if dec.selected_ids and dec.selected_ids[0] in id_to_idx:
                        ctx = items[id_to_idx[dec.selected_ids[0]]]["context"]
                        prompt = f"Reference passage:\n{ctx}\n\nQuestion (answer with ONLY the short answer phrase): {q}"
                    else:
                        prompt = f"Answer with ONLY the short answer phrase: {q}"
                else:
                    prompt = f"Answer with ONLY the short answer phrase: {q}"
                if args.no_think:
                    prompt = prompt + " /no_think"
                t0 = time.perf_counter()
                res = eng.generate([{"role": "user", "content": prompt}], max_tokens=args.max_tokens, temperature=0.0, mokv_mode=mode, namespace="squad")
                walls.append(time.perf_counter() - t0)
                ptoks.append(res.prompt_tokens)
                ans = extract_final_answer(res.text)
                ok = substring_match(ans, it["golds"])
                f1s.append(token_f1(ans, it["golds"]))
                sub_ok += int(ok)
                if idx < 3:
                    samples.append({"title": it["title"], "q": q, "golds": it["golds"], "out": ans, "ok": ok})
            rec = {
                "condition": name,
                "substring_acc": f"{sub_ok}/{len(items)} ({100*sub_ok/len(items):.1f}%)",
                "mean_f1": round(100.0 * statistics.mean(f1s), 1),
                "mean_prompt_tokens": round(statistics.mean(ptoks), 1),
                "total_wall_s": round(sum(walls), 2),
                "samples": samples,
            }
            print(f"[{name:24s}] acc={rec['substring_acc']} | F1={rec['mean_f1']} | ptok={rec['mean_prompt_tokens']} | wall={rec['total_wall_s']}s")
            return rec

        rows = [
            eval_cond("no_memory", "off", "none"),
            eval_cond("dense_embedding_rag", "off", "dense"),
            eval_cond("mokv_router_rag", "off", "mokv_router"),
            eval_cond(f"mokv_{args.quant}_top1", "auto", "none"),
        ]
        if args.output:
            Path(args.output).write_text(
                json.dumps(
                    {
                        "benchmark": "public_squad_v11_200q",
                        "dataset": "Stanford SQuAD v1.1 dev",
                        "model": args.model,
                        "quant": args.quant,
                        "max_tokens": args.max_tokens,
                        "dense_embedder": args.embedder,
                        "dense_recall_at_1": f"{dense_r1}/{len(items)}",
                        "mokv_router_recall_at_1": f"{mokv_r1}/{len(items)}",
                        "mokv_encode_s": mokv_enc_s,
                        "mokv_disk_mb": disk_mb,
                        "results": rows,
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
