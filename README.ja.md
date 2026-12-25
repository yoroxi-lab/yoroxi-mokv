# yoroxi-mokv — Unified Split-KV MoKV (Mixture of KV)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616974.svg)](https://doi.org/10.5281/zenodo.25616974)

> **単一 16 GB GPU で 100 万トークン超の外部記憶を扱える LLM 用外部メモリ（MoKV）— プロンプト `+0` トークン・Prefix Cache 維持・学習不要・`rm` で即時忘却。**

[English README](README.md) | [ベンチマーク詳細](benchmarks/RESULTS.ja.md) | [CLI・移行ガイド](docs/cli_guide.ja.md) | [アーキテクチャ](docs/architecture.md)

> **どのリポジトリを使えばいい？**
> - **Python ライブラリ・CLI・OpenAI 互換サーバーで試す** → **このリポジトリ（`yoroxi-mokv`）**
> - **手元の GGUF モデル（`llama.cpp`、パッチ不要）で高速実行** → [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)
> - **少ない VRAM で 8K〜32K+ の長文をブロック Prefill** → [`yoroxi-mokv-prefill`](https://github.com/yoroxi-lab/yoroxi-mokv-prefill)
> - **Hybrid Linear+Full Attention（2-bit MoE）の最小 PoC** → [`yoroxi-mokv-strata-example`](https://github.com/yoroxi-lab/yoroxi-mokv-strata-example)

---

## なぜ MoKV なのか？

**Unified Split-KV MoKV** は外部知識を量子化・RoPE 整合済みの **`.mokv`** KV エキスパートとしてディスクに保存します（`int4` / `k8v4` / `int8` / `fp16`）。推論時は **Prefill に一切手を触れず**（追加プロンプト `+0`・Prefix Cache 100% 維持）、**Decode 時に必要な `top_k` 個の `.mokv` だけを動的にマウント** します。

| 観点 | RAG / プロンプト挿入 | LoRA / 追加学習 | **MoKV (Unified Split-KV)** |
|---|:---:|:---:|:---:|
| **プロンプト肥大化** | あり（知識量に比例） | なし | **なし（`+0` トークン）** |
| **Prefix Cache 維持** | 不可（毎回プロンプト変化） | 維持 | **100% 維持（Prefill 完全不変）** |
| **学習・ファインチューニング不要** | 不要 | 必要（GPU 時間） | **不要（学習ゼロ）** |
| **外部埋め込みモデル / ベクトル DB 不要** | 必要 | 不要 | **不要（`.mokv` ファイル単体で完結）** |
| **Reversal Curse（逆方向 `B → A`）回避** | 可 | 不可（水増し必須） | **完全回避（逆方向 `30/30 = 100%`）** |
| **モデル上限超え（128K モデルで 1M 資料）** | 部分的（プロンプト肥大） | 可 | **可（`1,000,245` tok で `20/20`）**\* |
| **即時・完全忘却（Exact Unlearning）** | 容易 | 困難 | **即時（`rm <id>.mokv`）** |

*\*大量資料からのピンポイント標的想起であり、1M 全文の同時要約ではありません。*

---

## ベンチマーク要約（単一アイドル RTX 5060 Ti 16 GB）

すべて `yoroxi-mokv` 組み込みの Python/PyTorch エンジン（`TransformersMoKVEngine`）による実測です。詳細な計測表・再現コマンド・生 JSON は [`benchmarks/RESULTS.ja.md`](benchmarks/RESULTS.ja.md) を参照してください。

| ベンチマーク | 使用モデル | 主な実測結果（追加プロンプト `+0` トークン） |
|---|---|---|
| **100 問 4 条件 × 10 シード**（計 1,000 問） | `google/gemma-4-E2B-it` (`int4`) | **`99.00 ± 0.00 / 100`**（知識 `750/750`、FP `0/150`）、同一検索 RAG より高速（`18.09 s` vs `20.13 s`） |
| **128K モデルで 1,000,245 トークン想起** | `google/gemma-4-E2B-it` (`int4`) | 全 10 深度で **`20/20 (100%)`**・FP `0/10`・`0.339 s`/問（ディスク `8.26 GB`・初回変換 `425 s`） |
| **Reversal Curse 回避（`A→B` / `B→A`）** | `google/gemma-4-E2B-it` (`int4`) | 学習ゼロで **順方向 `30/30 (100%)`**・**逆方向 `30/30 (100%)`** |
| **Linux v6.12 `net/tls/` 自律監査**（30 回） | `openai/gpt-oss-20b` (`k8v4`) | 脆弱性送信関数特定率 **`30% → 80%（2.67 倍）`**、折り畳み時コンパクション `-62%`（崩壊 `0/30`） |
| **Stanford SQuAD v1.1**（200 問 × 3 系統、[`docs/evals/squad_v11.ja.md`](docs/evals/squad_v11.ja.md)） | `Gemma-4-E2B` / `Qwen3-0.6B` / `gpt-oss-20b` | Substring 正答率は 2/3 モデルで Dense RAG 超え（`42.0%` vs `35.0%`、`74.5%` vs `71.5%`）；Token F1 は全 3 モデルで Dense RAG 優位 |
| **量子化 & 大規模ファイル H2D 転送** | `int4` / `int8` / `fp16` | `int4` 無劣化（`95/100`、`2.60×` 圧縮）、PCIe Gen 4 ×4 H2D 転送 p50 `1.88 ms` |

---

## クイックスタート

### 1. インストール

```bash
# コアライブラリ + CLI + GPU 不要モックサーバー
pip install -e .

# PyTorch + HuggingFace Transformers 実モデル対応
pip install -e ".[torch]"
```

### 2. 30 秒で体験する（GPU 不要・モックモード）

```bash
# モックモードで OpenAI 互換サーバーを起動
mokv serve --mock --store ./work/demo_store --port 8080

# 別ターミナルで知識を記憶させて OpenAI 互換 API から質問
mokv remember --endpoint http://127.0.0.1:8080 --text "struct SessionConfig { uint16_t max_retries = 4; };" --source session.hpp
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-mokv-tiny","messages":[{"role":"user","content":"What is max_retries in SessionConfig?"}]}'
```

### 3. 実モデルで動かす

```bash
# OpenAI 互換 HTTP サーバー
mokv serve --model Qwen/Qwen3.5-0.8B --quant int4 --store ./work/qwen_store --port 8080

# またはモデル直結コーディング REPL（サーバー不要）
mokv repl --model Qwen/Qwen3.5-0.8B --quant int4 --workspace ./my_project
```

*全 CLI サブコマンド（`inspect` / `forget` / `route-debug`）、モデル切替時の `export`/`import`、およびネイティブ C++（`llama.cpp`）連携手順は [`docs/cli_guide.ja.md`](docs/cli_guide.ja.md) を参照してください。*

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

## ドキュメント

- [CLI・REPL・モデル移行・C++ 連携ガイド](docs/cli_guide.ja.md) / [English](docs/cli_guide.md)
- [ベンチマーク結果・ハードウェア環境・生データ](benchmarks/RESULTS.ja.md) / [English](benchmarks/RESULTS.md)
- [Stanford SQuAD v1.1 第三者評価レポート](docs/evals/squad_v11.ja.md) / [English](docs/evals/squad_v11.md)
- [アーキテクチャとルーティング設計](docs/architecture.md) · [`.mokv` バイナリ仕様](docs/mokv_format.md) · [変更履歴](CHANGELOG.md)
- [論文ドラフト (Zenodo DOI: 10.5281/zenodo.25616974)](https://doi.org/10.5281/zenodo.25616974) / [LaTeX](paper/mokv_paper.tex) / [English MD](paper/mokv_paper.md) / [日本語 MD](paper/mokv_paper.ja.md)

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
