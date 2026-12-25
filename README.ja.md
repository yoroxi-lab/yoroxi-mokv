# yoroxi-mokv — Unified Split-KV MoKV (Mixture of KV)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616974.svg)](https://doi.org/10.5281/zenodo.25616974)

> **少ない VRAM（16 GB GPU）でも、100 万トークン超の外部記憶を高速・学習不要・即時忘却つきで使える LLM 用外部メモリ（MoKV）です。**

[English README](README.md) | [ベンチマーク詳細 (benchmarks/RESULTS.ja.md)](benchmarks/RESULTS.ja.md)

> **どのリポジトリを使えばいい？**
> - **Python や OpenAI 互換サーバーで気軽に試したい** → **このリポジトリ（`yoroxi-mokv`）**
> - **普段の GGUF モデル（`llama.cpp`）で高速に動かしたい** → [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)
> - **少ない VRAM で 8K〜32K+ の長文を OOM せずに速く読みたい** → [`yoroxi-mokv-prefill`](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)
> - **Hybrid Linear+Full Attention（2-bit MoE）の最小 PoC を見たい** → [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)

## 何が嬉しいのか？

1. **メリット①：少ない VRAM でも巨大な資料から答えを引ける（16 GB GPU で 100 万トークン超）**: コンテキスト上限 128K のモデル（`google/gemma-4-E2B-it`）でも、上限の `7.6 倍` にあたる **`1,000,245` トークン** の合成コーパス（ディスク `8.26 GB`、初回エンコード `425 秒`）からピンポイントに **`20/20 (100%)`** 想起（誤発火 `0/10`）できます（※大量資料からのピンポイント想起であり、1M 全文の同時要約ではありません）。
2. **メリット②：プロンプトを増やさず（`+0` トークン）会話キャッシュを維持**: 知識が増えてもプロンプトは `+0` トークンのままで Prefix Cache も壊れません。`google/gemma-4-E2B-it` では同一検索 RAG より高速（1M トークンで `0.339 秒` vs `0.352 秒`、100 問で `18.09 秒` vs `20.13 秒`、SQuAD で `26.19 秒` vs `32.78 秒`）。※トレードオフ：本 Python リファレンス実装では、回答が長めになるモデルや Decode 途中の切替が多い条件（SQuAD の `Qwen3-0.6B` / `gpt-oss-20b`、`net/tls/`）で壁時間が RAG より長くなる場合があります。高速なネイティブ C++ 実行は [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) を参照してください。
3. **メリット③：学習不要・外部 DB 不要で、即座に覚えて即座に忘れられる**: LoRA も外部埋め込みモデルもベクトル DB も不要。`.mokv` ファイルを保存するだけで即記憶、削除（`rm <id>.mokv`）だけで完全忘却でき、「A は B」と教えるだけで逆向きの「B は何？」にも **`30/30 (100%)`** 答えられます。
4. **実コード＆公開ベンチマークでも実証済み**: Linux カーネル `net/tls/` 全 12 ファイルの自律調査で脆弱性送信関数の特定率を **`30% → 80%（2.67 倍）`** に向上（`openai/gpt-oss-20b`）し、会話履歴の自動コンパクション回数も **`-62%`** 削減しました。Stanford SQuAD v1.1（200 問 × 3 モデル系統）でも追加プロンプト `+0` で動作し、Substring Accuracy では 3 モデル中 2 モデルで Dense RAG を上回る一方、Token F1 では 3 モデルとも Dense RAG が上回ります（詳細は [`docs/evals/squad_v11.ja.md`](docs/evals/squad_v11.ja.md)）。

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

## MoKV が向かないケース（トレードオフと既知の制約）

どのようなアーキテクチャにも必ずコストがあります。実測に基づき、MoKV が通常の Prefill や RAG より**不利・悪化しやすいワークロード**を正直に整理します：

1. **1 回きり（使い捨て）の文書読み込み**: `.mokv` の初回エンコードに先行時間とディスク容量がかかります（例：`gemma-4-E2B-it` で 1M トークンあたり `425 秒`・`8.26 GB`）。1 回しか質問しない文書なら通常の Prefill や RAG の方がトータルで高速です。
2. **コーパス全文を横断する密な要約・大規模比較**: MoKV は固定の KV 上限枠（例：Sliding-Window 制限内）に `top_k` 個のエキスパートのみをマウントします。大規模ライブラリからの**標的想起**には強い一方、1M トークン全体を一度に要約する用途には向きません。
3. **言い換え質問・マルチホップ検索（字面ルーター単体時）**: 正しいエキスパートが選ばれれば KV 注入自体は高品質ですが、字面ルーター単体では言い換え質問で Dense Embedding RAG に劣後します（SQuAD v1.1 の Token F1 では 3 モデルとも Dense RAG 優位、500 問 C++ 評価でも Substring 正答率 `-6.2%`）。より強い Dense／ハイブリッド検索器と組み合わせることで改善可能です。
4. **プロンプトに余裕で収まる短い文書・仕様書**: コンパクションなしで全文がコンテキストに収まる短い仕様書は、狭い KV 枠に折り畳むよりそのままプロンプトに入れた方がシンプルかつ高品質です。
5. **モデル間の可搬性とディスク容量**: `.mokv` バイナリは元モデル固有（`model_identify` で厳格照合）のため、別モデルへ移行する際は UTF-8 サイドカーからの再エンコード（`mokv export` / `mokv import`）が必要であり、ディスク容量も生テキストより大きくなります。
6. **Python リファレンス実装での頻繁な Decode 途中切替**: 本 Python 実装では Decode 途中の PyTorch キャッシュ再構築コストにより、出力が長いモデルや切替が多い条件では壁時間が RAG より長くなる場合があります（ネイティブ C++ の高速実行は [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) を参照）。

**使い分けの目安**：**繰り返し参照する** 外部知識・大規模コードベース・長時間エージェントなど、「プロンプト肥大ゼロ・Prefix Cache 維持・`rm` による即時忘却」が効く場面で MoKV の真価が発揮されます。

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

### 5. オプション：高速なネイティブ C++ で試す（`yoroxi-mokv-llama-example`）

ネイティブ GPU 速度（`80〜490 tok/s`）や GGUF モデル（4B〜30B 等）で試したい場合は、上流 `llama.cpp` にパッチ不要で統合した [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) を利用できます：

```bash
git clone --recursive https://github.com/yoroxi-lab/yoroxi-mokv-llama-example.git
cd yoroxi-mokv-llama-example
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target mokv-llama -j

# 5 ステップ動作確認 & C++ 3 条件ベンチマーク
./build/mokv-llama --model /path/to/model.gguf --demo
./build/mokv-llama --model /path/to/model.gguf --bench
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
  version      = {0.5.0},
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
