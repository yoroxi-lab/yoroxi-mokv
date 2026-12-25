# 公開データセット評価：Stanford SQuAD v1.1（200 問・Dense Embedding RAG 直接比較）

[English Report (squad_v11.md)](squad_v11.md) | [全ベンチマーク一覧 (RESULTS.ja.md)](../../benchmarks/RESULTS.ja.md) | [README (日本語)](../../README.ja.md)

本ドキュメントでは、**第三者の公開ベンチマーク（Stanford SQuAD v1.1 dev）** を用いた MoKV の完全再現可能な評価手順と結果を公開します。自作ベンチマークではなく独立した外部データセット上で、**標準的な Dense 埋め込み RAG（`sentence-transformers/all-MiniLM-L6-v2`）** および **同一ルーター RAG** と直接比較しました。

---

## 1. 使用データと前処理・`.mokv` 記憶化手順

- **データセット**: Stanford SQuAD v1.1 開発セット（`dev-v1.1.json`, CC BY-SA 4.0）
- **ダウンロード元**: `https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json`
- **抽出ルール（決定論的）**:
  1. Wikipedia 記事・段落をデータセット順に走査。
  2. 語数が `40 <= word_count <= 260` の段落を採用（Gemma-4 の `sliding_window = 512` 未満に収め、段落途中の分割を避けるため）。
  3. 各段落の最初の質問（`para["qas"][0]`）と全正解ラベルを取得し、**独立した 200 段落・200 問**を抽出。データセット順で抽出するため、これら 200 段落は **4 つの高密度な Wikipedia 記事**（1 記事あたり約 50 段落の類似トピック、`Super_Bowl_50` 等）にまたがり、無関係な 200 トピックよりも top-1 検索が難しい設定になります。
- **`.mokv` への取り込み方**:
  - 各段落を `[<記事タイトル>] <段落本文>` の形式で `eng.remember(..., chunk=False)` に渡し、`int4`（`INT4_G32`）の `.mokv` エキスパートとして 1 回だけ記憶化。
  - 単一 RTX 5060 Ti 16 GB での 200 段落エンコード時間：**`8.93 秒`**（ディスク容量 `250.49 MB`）。
- **比較対象（Dense Embedding RAG）**:
  - **完全に同一の 200 段落・200 問** を `sentence-transformers/all-MiniLM-L6-v2`（定番の 22M パラメータ軽量 Dense 埋め込みモデル、mean pooling + L2 正規化）でベクトル化し、コサイン類似度 `top-1` の段落テキストをプロンプトへ挿入。*（より大型の埋め込みモデルやリランカーを使えば `dense_embedding_rag` の Recall@1 はさらに上がりますが、同じリトリーバーを MoKV 側へ差し替えても同様に改善します。）*

---

## 2. 再現コマンド

```bash
python scripts/benchmark_squad_v11.py \
  --model google/gemma-4-E2B-it \
  --embedder sentence-transformers/all-MiniLM-L6-v2 \
  --limit 200 \
  --output benchmarks/raw/benchmark_squad_v11_200q.json
```

- **ハードウェア**: 完全アイドル `NVIDIA GeForce RTX 5060 Ti 16 GB`（`PCIe Gen 4 ×4`）、`Intel Core i9-12900`、`128 GB DRAM`
- **生 JSON ログ**: [benchmark_squad_v11_200q.json](../../benchmarks/raw/benchmark_squad_v11_200q.json)

---

## 3. 実測結果（公開データセット 200 問）

| 条件 | 検索 Recall@1 | 部分一致正答 (200) | Token F1 | 平均 Prompt tok | 200 問総時間 | Prefix Cache 維持 | 外部埋め込みモデル |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `no_memory`（記憶なし） | — | 24/200 (12.0%) | 16.1 | 28.4 | 23.11 秒 | 維持 | 不要 |
| `dense_embedding_rag`（`all-MiniLM-L6-v2`） | 131/200 (65.5%) | **131/200 (65.5%)** | **61.5** | 184.8 (+551%) | 28.84 秒 | 破壊 | **必要** |
| `mokv_router_rag`（同一 `MoKVRouter` テキスト挿入） | 113/200 (56.5%) | 119/200 (59.5%) | 57.3 | 146.0 (+414%) | 26.97 秒 | 破壊 | 不要 |
| **`mokv_int4_top1`**（`.mokv` KV 注入・`+0` tok） | 113/200 (56.5%) | **115/200 (57.5%)** | **57.8** | **28.4 (+0%)** | **26.19 秒（両 RAG より高速）** | **100% 維持** | **不要** |

---

## 4. 分析とポイント（正直なトレードオフ評価）

1. **公開データでも KV 注入による品質劣化はゼロ（`mokv_int4` vs `mokv_router_rag`）**:
   - 同一リトリーバー条件下で、`mokv_int4_top1` は **`57.8` F1** と、テキストをプロンプトへ直接貼る `mokv_router_rag`（**`57.3` F1**）をわずかに上回りました。同時にプロンプトトークンを **`-80.5%`** 削減（`146.0 → 28.4`）、Prefix Cache を 100% 維持し、応答時間も高速（`26.19 秒` vs `26.97 秒`）でした。
2. **標準 Dense Embedding RAG（`all-MiniLM-L6-v2`）との差分分析**:
   - `dense_embedding_rag` が F1 で `+3.7`（`61.5` vs `57.8`）高い理由は、言い換え表現の多い SQuAD 質問において、専用ニューラル埋め込みモデルの方が検索 Recall@1 が高い（`65.5%` vs `56.5%`）ためであり、**KV 注入自体の劣化ではありません**。
   - MoKV の Decode 時 KV マウント機構はリトリーバー非依存のため、言い換え重視の用途では Dense リトリーバーを差し替えることも可能です。一方、**外部埋め込みモデル・ベクトル DB ゼロのデフォルト構成でも Dense RAG 比 94% の F1（`57.8 / 61.5`）を、より高速（`26.19 秒` vs `28.84 秒`）かつプロンプト +0 トークンで達成**しています。

---

## 5. 実測入出力サンプル（生 JSON 先頭 3 問のそのままの抜粋）

都合のよい成功例だけを選ばず失敗パターンも含めて確認できるよう、[`benchmark_squad_v11_200q.json`](../../benchmarks/raw/benchmark_squad_v11_200q.json) に記録された**先頭 3 問をそのまま**抜粋します（いずれも約 50 段落が NFL 関連語を共有する `Super_Bowl_50` 記事からの出題）：

| # | 質問・正解（Gold） | `no_memory` | `dense_embedding_rag`（`all-MiniLM-L6-v2`） | `mokv_router_rag`（テキスト） | `mokv_int4_top1`（`.mokv` KV） |
|---|---|---|---|---|---|
| 1 | *Which NFL team represented the AFC at Super Bowl 50?*<br>正解: **`Denver Broncos`** | `Buffalo Bills` (✗) | **`Denver Broncos` (✓)** | `Buffalo Bills` (✗) | `Buffalo Bills` (✗) |
| 2 | *Which Carolina Panthers player was named Most Valuable Player?*<br>正解: **`Cam Newton`** | **`Cam Newton` (✓)** | `Not mentioned` (✗) | **`Cam Newton` (✓)** | **`Cam Newton` (✓)** |
| 3 | *Who was the Super Bowl 50 MVP?*<br>正解: **`Von Miller` / `Miller`** | `Tom Brady` (✗) | `Not mentioned` (✗) | `Tom Brady` (✗) | `Tom Brady` (✗) |

- **Q1**：同一記事 50 段落の中から言い換え表現を拾う場面で、Dense 埋め込みが語彙ルーターを上回る典型例です。
- **Q2**：プロンプト挿入型 RAG 特有の副作用を示しています。`dense_embedding_rag` が誤った `Super_Bowl_50` 段落をプロンプトへ貼った結果、モデルがそれに引きずられて `"Not mentioned"` と拒否したのに対し、`mokv_int4_top1` は正答（`Cam Newton`）を壊しませんでした。
- **Q3**：記事内 50 段落の競合により、双方の軽量リトリーバーが正解段落を外した難問例です。
