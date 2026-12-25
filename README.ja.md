# yoroxi-mokv — Unified Split-KV MoKV (Mixture of KV)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616974.svg)](https://doi.org/10.5281/zenodo.25616974)

> **学習不要・RAG 用埋め込みモデル／ベクトル DB 不要・プロンプト肥大化なし・Prefix Cache 破壊なし・Reversal Curse なし。コンテキスト上限 128K のモデル × 16 GB 単一 GPU で 1,000,000 トークン超の外部記憶を扱う MoKV リファレンス実装。**

[English README](README.md) | [ベンチマーク詳細 (benchmarks/RESULTS.ja.md)](benchmarks/RESULTS.ja.md)

### ひと目でわかる MoKV の強み（単一 RTX 5060 Ti 16 GB 実測）

- **128K 上限モデルで 1,000,245 トークン想起（`google/gemma-4-E2B-it`・上限の 7.6 倍）**: 0〜100% 全 10 深度（日英 20 問）で **`20/20 (100%)`**・誤発火 **`0/10`**・追加プロンプト **`+0` トークン**・**`0.339 秒`/問**（`full_context` は実行不可）。
- **Reversal Curse（逆転の呪い）ゼロ（`google/gemma-4-E2B-it`）**: `"A is B"` の 1 文を記憶するだけで **順方向 `30/30 (100%)`・逆方向 `30/30 (100%)`**（学習・`"B is A"` 水増し不要）。
- **学習不要 ＆ RAG 用埋め込みモデル／ベクトル DB 不要**: LoRA も外部 Embedding モデルもベクトル DB も不要。同一モデル向けに量子化 `.mokv` ファイル（`int4` / `k8v4` / `int8` / `fp16`）をディスクへ保存するだけで即時記憶・即時完全忘却（`rm <id>.mokv`）でき、モデル切替時もサイドカーテキストから `mokv export` / `mokv import` でロスレス移行可能。
- **Prefill & Prefix Cache を 100% 維持**: プロンプトを 1 トークンも増やさず、Decode 時だけ動的に `top_k` 個の `.mokv` を接続。
- **速度低下がほぼゼロ（単一想起・1M 規模では通常 RAG より高速）**: `N=1,000` ルーティング **`0.065 ms`**（p50）、PCIe Gen 4 ×4 H2D KV 転送 **`1.88 ms`**（p50）。実測の総応答時間も同一リトリーバー RAG より高速（100 問：`18.09 秒` vs `20.13 秒`、1M トークン：`0.339 秒` vs `0.352 秒`）。
- **Linux カーネル全 12 ファイル（7,359 行）の自律調査（`openai/gpt-oss-20b` MXFP4 ＋ `k8v4`・2K 上限）**: 全 30 セッションで脆弱性関数特定率を **`30% → 80%（2.67 倍）`** へ向上、自動コンパクション **`-62%`** 削減。

---

## MoKV の特徴（従来手法との比較）

| 観点 | RAG / プロンプト挿入 | LoRA / 追加学習 | **MoKV (Unified Split-KV)** |
|---|:---:|:---:|:---:|
| **プロンプト肥大化** | あり（知識量に比例） | なし | **なし（`+0` トークン）** |
| **Prefix Cache 維持** | 不可（毎回プロンプト変化） | 維持 | **100% 維持（Prefill 完全不変）** |
| **学習・ファインチューニング不要** | 不要 | 必要（GPU 時間） | **不要（学習ゼロ）** |
| **外部埋め込みモデル / ベクトル DB 不要** | 必要 | 不要 | **不要（`.mokv` ファイル単体で完結）** |
| **Reversal Curse（逆方向 `B → A`）回避** | 可 | 不可（水増し必須） | **完全回避（逆方向 `30/30 = 100%`）** |
| **モデル上限超え（128K モデルで 1M 資料）** | 部分的（プロンプト肥大） | 可 | **可（`1,000,245` tok で `20/20 = 100%`）** |
| **即時・完全忘却（Exact Unlearning）** | 容易 | 困難 | **即時（`.mokv` 削除のみ）** |

- **Prefill に一切介入しない**: 既存の Prefix Cache 再利用ロジックに悪影響を与えません。
- **アーキテクチャ非依存 & 量子化汎用**: Dense / MoE / Hybrid 構造を問わず同一機構で動作し、`int4` / `k8v4` / `int8` / `fp16` の `.mokv` 保存に対応します（`.mokv` バイナリ自体は `model_identify` でモデル固有にバインドされ、異種モデル間移行はサイドカー UTF-8 テキストからの `mokv export` / `mokv import` でロスレスに行えます）。
- **スケールしても定数コスト**: 記憶が増えても Decode 時に読み込むのは Router が選んだ `top_k` 個（既定 1〜2 個）の `.mokv` のみです。
- **コンパクトな `.mokv`（`YRNKV002` v2）バイナリ形式**: `int4` / `k8v4` / `int8` / `fp16` 量子化および 32 バイト `model_identify` バインドを備えたシャード永続化フォーマット。

---

## ベンチマークハイライト

すべての計測は外部推論サーバを一切使わず、`yoroxi-mokv` 組み込みの Python/PyTorch エンジン（`TransformersMoKVEngine`）＋完全アイドル GPU（`RTX 5060 Ti 16 GB`, `PCIe Gen 4 ×4`）で実施しています。詳細なハードウェア仕様・再現コマンド・生 JSON ログは [benchmarks/RESULTS.ja.md](benchmarks/RESULTS.ja.md)（[English](benchmarks/RESULTS.md)）を参照してください。

- **100 問 4 条件比較 & 10 シード再現性（`google/gemma-4-E2B-it`, 計 1,000 クエリ, `T=0.2`）**: `mokv_int4`（`top_k=1`）が **`99.00 ± 0.00 / 100`**（知識想起 **`750/750 = 100%`**、無関係誤発火 **`0/150 = 0%`**、旧版漏洩 `0`、即時忘却 `100%`）を **プロンプト +0 トークン** で達成し、同一リトリーバー通常 RAG（`20.13 秒`）および全文プロンプト（`55.02 秒`）より高速（`18.09 秒`）。
- **`int4` 量子化劣化ゼロ**: `int4`（`14.94 MB`）・`int8`（`22.33 MB`）・`fp16`（`38.88 MB`）で精度完全一致（**`95/100`**、`2.60×` 圧縮）。
- **大規模ルータースケーリング（`N = 1,000 .. 10,000`）**: `content_token_filter=True` で自然文誤発火を `40% → 0%` に解消し、`N=1,000` p95 遅延を **`4.66×` 高速化**（`0.123 ms`）。
- **大規模ファイル記憶化 & PCIe Gen 4 ×4 H2D 転送（Linux v6.12 `net/tls/tls_sw.c`, 2,790 行 / 27,824 tok）**: 全ファイルを **`8.41 秒`** で `142` 個の `int4` `.mokv` へ記憶化（クエリプロンプト **`-99.64%`**）、PCIe H2D KV 転送 **p50 `1.88 ms`**（実効 `3.75 GB/s`）。
- **自律マルチファイル調査（Linux v6.12 `net/tls/` 全 12 ファイル / 7,359 行、`openai/gpt-oss-20b` MXFP4 ＋ `k8v4`、3 条件 × 10 シード＝30 セッション）**: 16 GB 単一 GPU・2,048 トークン自動コンパクション条件で、脆弱性送信関数の特定率を **`3/10 (30%)` → `8/10 (80%, 2.67 倍)`** へ向上（`mokv_on_folded` は `read` 本文を一切コンテキストに載せずコンパクション回数を **`-62%`** 削減、全 30 セッションで出力崩壊 **0/30**）。
- **128K 上限モデル × 16 GB GPU で 1,000,245 トークン想起（`google/gemma-4-E2B-it`）**: コンテキスト上限の `7.6 倍`（3,000 チャンク・`8.26 GB`）を `int4` 記憶化し、全 10 深度（0〜100%、日英 20 問）で **`20/20 (100%)`**・誤発火 **`0/10`**・**`+0` プロンプトトークン**・**`0.339 秒`/問**（RAG `0.352 秒` より高速、`full_context` は実行不可）。
- **Reversal Curse（逆転の呪い）完全回避（`google/gemma-4-E2B-it`・日英 30 事実 × 双方向）**: 順方向 1 文のみを記憶し、学習・水増しゼロで **順方向 `30/30 (100%)`・逆方向 `30/30 (100%)`** を達成。
- **第三者公開データセット — Stanford SQuAD v1.1（200 問 × 3 モデル系統・Dense Embedding RAG 比較、[docs/evals/squad_v11.ja.md](docs/evals/squad_v11.ja.md)）**: `google/gemma-4-E2B-it`（`57.8` F1 > 同一ルーター RAG `57.3`・最速 `26.19 秒`）、`Qwen/Qwen3-0.6B`（**`42.0%`** > Dense RAG `35.0%`）、`openai/gpt-oss-20b`（`k8v4`, **`74.5%`** > Dense RAG `71.5%`・同一ルーター RAG `66.5%`）の 3 系統すべてで **プロンプト `+0` tok・Prefix Cache 100%・外部埋め込みモデルゼロ** を実証。

---

## クイックスタート

```bash
# インストール（コア + CLI + モックサーバー）
pip install -e .

# PyTorch + HuggingFace Transformers 実モデル対応
pip install -e ".[torch]"
```

### 1. 体験用 REPL ハーネス（モデル直結・サーバー不要）

`read` / `write(edit)` / `ls` / `grep` の結果を即座に `.mokv` へ折り畳み、プロンプトには `file_id`・ファイル名・更新日時＋直近数ターンだけを残して会話できます。

```bash
# GPU なしのモック体験
mokv repl --mock --workspace .

# 実モデル直結（OpenAI API サーバー不要）
mokv repl --model Qwen/Qwen3.5-0.8B --quant int4 --workspace ./my_project
```

### 2. 簡易 OpenAI API 互換サーバーの起動

```bash
# GPU なしのモック動作テスト
mokv serve --mock --store ./work/demo_store --port 8080

# 実モデル（HuggingFace）での起動
mokv serve --model Qwen/Qwen3.5-0.8B --quant int4 --store ./work/qwen_store --port 8080
```

### 3. CLI ツールの使い方

```bash
# ファイルやディレクトリを .mokv 記憶化（ローカルまたはリモートサーバー）
mokv remember ./src --endpoint http://127.0.0.1:8080 --namespace project_a

# 記憶の一覧表示
mokv list --store ./work/demo_store

# .mokv ファイルの詳細確認
mokv inspect /path/to/abcd....mokv

# ルーティング判定（IDF / Z値 / MMR 除外 / Hysteresis）の可視化
mokv route-debug "SessionConfig の max_retries の型は？" --store ./work/demo_store

# 記憶の完全削除（Exact Unlearning）
mokv forget <mem_id> --store ./work/demo_store

# モデル切替時のエクスポート＆再インポート
mokv export --store ./work/old_store -o memories.jsonl
mokv import memories.jsonl --model google/gemma-4-E2B-it --store ./work/new_store
```

### 4. デモ & テスト実行

```bash
python scripts/demo_coding_recall.py
python scripts/verify_format_compat.py
pytest
```

---

## ドキュメント

- [ベンチマーク結果・ハードウェア環境・生データ (日本語: benchmarks/RESULTS.ja.md)](benchmarks/RESULTS.ja.md) / [English (benchmarks/RESULTS.md)](benchmarks/RESULTS.md)
- [変更履歴 (CHANGELOG.md)](CHANGELOG.md)
- [アーキテクチャとルーティング設計 (docs/architecture.md)](docs/architecture.md)
- [`.mokv` バイナリフォーマット仕様 (docs/mokv_format.md)](docs/mokv_format.md)
- [論文ドラフト 日本語版 (paper/mokv_paper.ja.md)](paper/mokv_paper.ja.md) / [English (paper/mokv_paper.md)](paper/mokv_paper.md) / [LaTeX (paper/mokv_paper.tex)](paper/mokv_paper.tex) / [Zenodo DOI (10.5281/zenodo.25616974)](https://doi.org/10.5281/zenodo.25616974)

## 引用（Citation）

```bibtex
@misc{shibuya2026mokv,
  author       = {Shibuya, Isao and {yoroxi-lab}},
  title        = {{MoKV (Mixture of KV): Prefill-Immutable, Decode-Time Dynamic External KV-Cache Routing for Large Language Models}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.4.0},
  doi          = {10.5281/zenodo.25616974},
  url          = {https://doi.org/10.5281/zenodo.25616974}
}
```

## ライセンスとオープンサイエンスに関する声明

**MIT License**（`SPDX-License-Identifier: MIT`）— 全文は [LICENSE](LICENSE) を参照してください。

`yoroxi-mokv` は、オープンソース推論基盤や研究開発・商用利用を問わず広く利用できるよう、法的制限の少ない **MIT ライセンス** で公開しています。

**著者からの声明（法的拘束力なし）**：本ライセンスに法的な利用禁止条項は設けていませんが、オープンな知識や研究の恩恵を受けながら、自社サービスの出力に対する蒸留や競合・コミュニティの進化を妨げる規約を掲げる事業者によって本技術が利用されることは、著者として極めて遺憾に思います。また、本プロジェクトの実装・設計思想・ノウハウをシステムやモデル学習に活用される場合は、`yoroxi-mokv` および [DOI: 10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974) のクレジットを明記していただけると幸いです。

## Star History

<a href="https://www.star-history.com/#yoroxi-lab/yoroxi-mokv&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=yoroxi-lab/yoroxi-mokv&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=yoroxi-lab/yoroxi-mokv&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=yoroxi-lab/yoroxi-mokv&type=Date" />
 </picture>
</a>
