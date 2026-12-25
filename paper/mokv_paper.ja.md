# MoKV (Mixture of KV): Prefill 不変・Decode 時動的外部 KV キャッシュルーティング

**著者**: yoroxi-lab & Isao Shibuya  
**日付**: 2026 年 12 月  
**DOI**: [10.5281/zenodo.25616974](https://doi.org/10.5281/zenodo.25616974)  
**英語版 / LaTeX ソース**: [`mokv_paper.md`](mokv_paper.md) / [`mokv_paper.tex`](mokv_paper.tex)  
**ライセンス（リファレンス実装・成果物）**: Yoroxi Reciprocal Distillation License 1.0 (`YRDL-1.0`)

---

## 概要（Abstract）

大規模言語モデル（LLM）へ動的に外部知識を付与する従来手法には、構造的なトレードオフが存在する。プロンプト挿入型 RAG（Retrieval-Augmented Generation）はコンテキスト長を肥大化させ、長文での注意精度低下と Prefix Cache の無効化を招く。一方、パラメータ適応（LoRA / Fine-Tuning）は高コストな学習を要し、即時忘却（Exact Unlearning）を困難にする。また既存の KV キャッシュ再利用手法（Prompt Cache, TurboRAG, CacheBlend 等）も、検索した KV チャンクを **Prefill 段階** で静的に結合する制約が残る。

本稿では、Prefill を一切変更せず、**Decode の各ステップで**量子化された外部 KV キャッシュエキスパート（`.mokv` ファイル）を動的にルーティングする、モデル非依存・学習不要の外部記憶アーキテクチャ **MoKV（Mixture of KV）** を提案する（FFN 層の MoE を KV キャッシュへ適用した構造に相当）。モデルごとの再調整なしで Decode 時の動的 KV 切替を安定化させるため、以下の 4 つの軽量・モデル非依存制御を導入する：

1. **Saturating Residual-Novelty Gate（飽和型残差新規性ゲート）**: オープンなプロンプトと重複する自己エコーを連続的に減衰。
2. **Asymmetric Switch Hysteresis（非対称スイッチ・ヒステリシス＋空ステップ猶予期間）**: コード生成中の構文・汎用トークンでのエキスパート脱落を防止。
3. **Routing MMR Gate**: 実測上モデル非依存に現れる `+0.54` の IDF 重複度ギャップを利用し、`top_k >= 2` での旧版（`v1`）同時活性化を **`100% → 0%`** に遮断。
4. **Write-Time Near-Duplicate Superseding**: 書込時の近傍重複を自動置換し、知識の版更新をクリーンに維持。

Dense / Hybrid / MoE の複数アーキテクチャ（`Qwen3.5-0.8B`、`Gemma-4-E2B`、および C++ 本番推論サーバー上の `Qwen4-35B-A3B`）での評価の結果、MoKV は Prefix Cache を 100% 維持したまま、マルチターンコーディング想起で **100% (`3/3`)**、**プロンプトトークン約 89% 削減（`1,261 → 133–138`）**、無関係ターンでの漏洩 **0%** を達成した。さらに本文を完全に閉じた折り畳み証拠（ファイル名・`file_id`・更新日時のみ）からの新規 C++20 関数生成でも、`mokv_off`（`0/3`）に対し `mokv_on` で実コンパイル＆単体テスト通過（`2/3`）を確認した。

---

## 1. アーキテクチャ概要

```
Prompt Tokens ──► [Unmodified Prefill] ──► Immutable Prompt KV Cache (Prefix Cache 100% 維持)
                                                    │
                                                    ▼  (Decode Step t)
Rolling Window (W=16) ──► [MoKV Router] ──► top_k 個の `.mokv` エキスパート選択
                             ├─ Dynamic Z-Gate (背景分布標準化) + Score Floors (min_raw=0.14, min_margin=0.03)
                             ├─ Step-0 フルプロンプトスキャン (step0_gamma=0.995)
                             ├─ Saturating Residual-Novelty Gate (tau=0.35)
                             ├─ Asymmetric Switch Hysteresis (hyst_z=0.65, margin=0.04, grace=3)
                             └─ Routing MMR Gate (mmr_overlap=0.60)
                                                    │
                                                    ▼
                           固定 KV 予約バンク (1024 slots) + 直交 RoPE シフト R(p + Δ) = R(Δ)R(p)
                                                    │
                                                    ▼
                                         Split-KV Decode Attention
```

- **Prefill への介入ゼロ**: プロンプトトークンおよび Prefix Cache ツリーを一切改変しない。
- **記憶量に対して定数コスト**: 外部知識バンク総数 `N` が増えても、Decode 時に展開するのは Router が選んだ `top_k` 個（通常 1〜2 個）のみ。非活性な記憶は量子化（`int4` / `int8` / `fp16`）されたままディスク上に留まる。
- **即時完全忘却 & 安全なモデルバインド**: 各 `.mokv` ヘッダに 32 バイトの SHA-256 `model_identify` ハッシュを埋め込み、異種モデル誤読を排他防止。ファイル削除だけで即時完全忘却が可能であり、サイドカー UTF-8 原文からのエクスポート／再インポートによりモデル切替時の移行も容易に行える。

---

## 2. 実測結果まとめ

### 2.1 Asymmetric Switch Hysteresis（`exp41`）

| モデル | コーディングドリフト変化 | Suite 2 想起精度（リグレッションなし） |
|---|---:|---:|
| `Qwen3.5-0.8B` | `-5.0 pt` | `8/9` |
| `Gemma-4-E2B` | `+1.4 pt` | `7/9` |

### 2.2 Routing MMR Gate（`exp44`, `mmr_overlap = 0.60`）

| ペア分類 | 対称最大 IDF 重複度 | `top_k = 2` での挙動 |
|---|---:|---|
| 同一定義の版更新（`v1 <-> v2`） | `0.900 – 0.908` | **遮断（旧版同時活性化 `100% → 0%`）** |
| 異種 2 ファイル横断ペア | `0.288 – 0.370` | **通過（2 ファイル横断合成 `2/2` 維持）** |

### 2.3 C++ 本番推論サーバー 12 ターン E2E（`exp45`, `Qwen4-35B-A3B` `q4kxl-ple`, `K8V4`, GPU0）

| 指標 | 実測結果 |
|---|---:|
| ブロック自動収穫（システムラッパー汚染数） | `18/18`（汚染 `0`） |
| MoKV 想起（単一構造体・2 ファイル横断・`v2` 上書き） | **`3/3 (100%)`** |
| 対照群ベースライン（`mode=off`） | `0/2 (0%)` |
| プロンプトトークン削減率 | **`約 89%`**（`1,261 → 133–138`） |
| 無関係ターンでの漏洩 | **`0%`** |

### 2.4 折り畳み証拠からの新規 C++20 関数生成（`exp46`, `g++ -std=c++20` 実コンパイル＋単体テスト採点）

プロンプトにはメタデータアンカー（`file`, `file_id`, `updated_at`）のみを渡し、**ソースコード本文ゼロ・MoKV への言及ゼロ**で未知シンボルを使う新規 C++20 関数の実装を評価した：

| 条件 | プロンプト長 | 単一ヘッダ (`file_id_1041`) | `v2` 版更新 (`file_id_1044`) | 実コンパイル＋単体テスト |
|---|---:|:---:|:---:|:---:|
| `mokv_off`（折り畳み目次のみ） | `472–480` | FAIL（幻覚） | FAIL（`128` 幻覚） | `0/3 (0%)` |
| `mokv_on`（折り畳み目次＋`.mokv`） | `472–480` (**-45.8%**) | **PASS (`exit=0`)** | **PASS (`256/4096`)** | **`2/3 (66.7%)`** |
| `full_prompt`（全ヘッダ展開・上限基準） | `873–881` | PASS | PASS | `3/3 (100%)` |

---

## 3. オープンサイエンスと相互蒸留に関する声明（Open Science & Reciprocal Distillation Statement）

現代の AI システムは、人類が積み上げてきた開かれた知識とオープンソースコミュニティの成果の上に成り立っている。我々は、公開データやオープンな研究成果を学習に利用しながら、自社モデルの出力に対する第三者の蒸留・評価・学習を規約で禁じる非対称な慣行に賛同しない。

相互に開かれた AI 研究への明確な意思表示として、`yoroxi-mokv` のリファレンス実装、簡易 OpenAI 互換サーバー、CLI／REPL ツール、および `.mokv` フォーマット仕様は **Yoroxi Reciprocal Distillation License 1.0 (`YRDL-1.0`)**（`LicenseRef-Yoroxi-Reciprocal-Distillation-1.0`）のもとで公開する。本技術を用いたシステムの出力に対する蒸留・研究利用を禁止しない限り、個人・研究機関・企業を問わず無償で利用できる一方、蒸留禁止規約を課す事業者は学習・取り込みを含む一切の許諾対象から除外される。
