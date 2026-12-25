# MoKV ベンチマーク結果 & 再現性レポート

[English Report (RESULTS.md)](RESULTS.md)

本ドキュメントでは、純粋な MoKV に関する全ベンチマークについて、**使用ハードウェア（GPU / VRAM / CPU / DRAM）・使用モデル・検証手法・再現コマンド・実測結果・生 JSON ログ（`benchmarks/raw/`）・レンダリング画像（`benchmarks/assets/`）** をまとめて公開します。

---

## テスト環境（ハードウェアスペック）

すべての検証はデータセンター級 GPU ではなく、ローカルのコンシューマ／ワークステーション環境で実施しました：

| 環境 | GPU / VRAM | CPU | メモリ（DRAM） | 実施したベンチマーク |
|---|---|---|---|---|
| **Host A（CUDA）** | NVIDIA GeForce RTX 5060 Ti（**VRAM 16 GB**、各計測は単一 GPU で実行） | Intel Core i9-12900（第 12 世代） | 128 GB（実効 123 GiB） | `google/gemma-4-E2B-it`（100 問 4 条件比較・10 シード 1,000 クエリ・量子化アブレーション・`mokv repl`・Vision QA）、`Qwen4-35B-A3B`（Linux v6.12 kTLS 10 回監査・Voxel Pagoda 3 シード）、`N=10,000` CPU ルーター計測 |
| **Host B（Level Zero）** | Intel Arc Pro B70（**VRAM 32 GB**） | Intel Core i3-12100（第 12 世代） | 64 GB（実効 61 GiB） | `Gemma-4-26B-A4B-it`（`Q4_G32`）実機サーバ Prefill TTFT・Decode レイテンシ内訳 |

---

## 1. 100 問独立 4 条件直接比較 & 10 シード再現性（計 1,000 クエリ）

- **環境 / モデル**: Host A（RTX 5060 Ti 16 GB）/ `google/gemma-4-E2B-it`（`bfloat16` 重み、`int4` `.mokv` KV エキスパート）
- **テスト構成**: 活性 75 エキスパートを `.mokv` に格納し、5 つの評価軸（計 100 問）で検証：
  - 単一事実想起 40 問（日英：科学・歴史・バッテリー技術・日本語宇宙探査）
  - 類似混同ペア 20 問（`SentinelNode-10-Alpha` vs `SentinelNode-10-Beta` 等）
  - 版上書き（`v1 → v2`）15 問（新版 `v2` の正確な想起と旧版 `v1` の漏洩ゼロを検証）
  - 即時忘却（`forget()` 後）10 問（削除した秘密値が一切出ないことを検証）
  - 無関係一般質問 15 問（英語 10 + 日本語 5、誤発火 FP 率を計測）
- **公平性**: `rag_top2` と `mokv_int4` は**完全に同一のリトリーバー**（`MoKVRouter`, `content_token_filter=True`）を共有し、プロンプトテキスト注入 vs Decode 時 KV 注入の差だけを純粋比較。
- **再現コマンド**:
  ```bash
  python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --top-k 1
  ```
- **生データ**: [benchmark_100q_4way.json](raw/benchmark_100q_4way.json) | [benchmark_100q_10seed.json](raw/benchmark_100q_10seed.json)

### 1.1 4 条件直接比較（`temperature = 0.0`）

| 条件 | 全体 (100) | 知識想起 (75) | 単一 (40) | 類似 (20) | 上書き (15) | 忘却 (10) | 無関係 (15) | 無関係 FP | 平均 Prompt tok | 100 問 総壁時計 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_memory` | 24/100 | 0/75 (0.0%) | 0/40 | 0/20 | 0/15 | 10/10 | 14/15 | 0/15 | 27.5 | 46.38 s |
| `rag_top2`（同一リトリーバー） | **99/100** | **75/75 (100%)** | 40/40 | 20/20 | 15/15 | 10/10 | 14/15 | 0/15 | 68.3 (+148%) | 20.13 s |
| **`mokv_int4`（`top_k=1`）** | **99/100** | **75/75 (100%)** | **40/40** | **20/20** | **15/15** | **10/10** | **14/15** | **0/15** | **27.5 (+0%)** | **18.09 s（最速）** |
| `mokv_int4`（`top_k=2`, `sr=0.65`） | 95/100 | 71/75 (94.7%) | 36/40 | 20/20 | 15/15 | 10/10 | 14/15 | 0/15 | 27.5 (+0%) | 18.19 s |
| `full_context`（上限基準） | 97/100 | 74/75 (98.7%) | 40/40 | 19/20 | 15/15 | 10/10 | 13/15 | 0/15 | 2,364.5 (+8,500%) | 55.02 s |

### 1.2 10 シード再現性（`temperature = 0.2`, 10 シード＝各条件 1,000 クエリ）

| 条件 | シード数 (`1..7, 42, 123, 2026`) | 全体（平均 ± 標準偏差） | 知識想起（750 問） | 無関係 FP（150 問） | 平均壁時計 / 100 問 |
|---|---:|---:|---:|---:|---:|
| `no_memory` | 10 | `24.00 ± 0.00` | `0/750 (0.0%)` | `0/150 (0.0%)` | 47.34 s |
| **`mokv_int4`（`top_k=1`）** | **10** | **`99.00 ± 0.00`** | **`750/750 (100.0%)`** | **`0/150 (0.0%)`** | **18.36 s** |

---

## 2. KV 量子化アブレーション（`fp16` vs `int8` vs `int4`）

- **環境 / モデル**: Host A（RTX 5060 Ti 16 GB）/ `google/gemma-4-E2B-it`（`top_k=2`, `secondary_ratio=0.65`、同一 100 問）
- **再現コマンド**:
  ```bash
  python scripts/benchmark_100q_4way.py --model google/gemma-4-E2B-it --top-k 2 --secondary-ratio 0.65 --quant-ablation
  ```
- **生データ**: [benchmark_quant_ablation.json](raw/benchmark_quant_ablation.json)

| フォーマット | 全体 (100) | 知識 (75) | 無関係 FP | `.mokv` 容量（75 件） | `fp16` 比圧縮率 | 100 問 総壁時計 |
|---|---:|---:|---:|---:|---:|---:|
| **`int4`（`INT4_G32`）** | **95/100** | **71/75 (94.7%)** | **0/15** | **14.94 MB** | **2.60× 削減** | **18.19 s** |
| `int8`（`INT8_PER_ROW`） | 95/100 | 71/75 (94.7%) | 0/15 | 22.33 MB | 1.74× 削減 | 18.25 s |
| `fp16`（`FP16`） | 95/100 | 71/75 (94.7%) | 0/15 | 38.88 MB | 1.00× | 18.28 s |

---

## 3. 大規模ルータースケーリング（`N = 12 .. 10,000`）& Content-Token フィルタ

- **環境**: Host A（Intel Core i9-12900 / 128 GB DRAM、純 Python ルーター CPU 計測）
- **再現コマンド**:
  ```bash
  python scripts/benchmark_scale_n10000.py
  ```

| バンク | `content_token_filter` | Recall@1 | 旧版 `v1` 同時発火 | 無関係 FP | 遅延 p50 | 遅延 p95 |
|---|---|---:|---:|---:|---:|---:|
| `N = 8`（日英自然文） | `False` | 8/8 (100%) | — | 4/10 (40%) | — | — |
| `N = 8`（日英自然文） | **`True`** | **8/8 (100%)** | — | **0/10 (0%)** | — | — |
| `N = 1,000`（日英自然文） | `False` | 8/8 (100%) | — | 0/10 (0%) | 0.143 ms | 0.573 ms |
| `N = 1,000`（日英自然文） | **`True`** | **8/8 (100%)** | — | **0/10 (0%)** | **0.065 ms** | **0.123 ms（4.66× 高速）** |
| `N = 1,000`（高密度コード） | `True` | 10/10 (100%) | 0% | 0/20 (0%) | 0.56 ms | — |
| `N = 10,000`（高密度コード） | `True` | 10/10 (100%) | 0% | 3/20 (15%) | 8.81 ms | — |

---

## 4. 実在 OSS カーネル脆弱性監査 — Linux v6.12 `net/tls/tls_sw.c`（各 10 回試行）

- **環境 / モデル**: Host A（RTX 5060 Ti 16 GB）/ `Qwen4-35B-A3B`（`Q4`, `temperature = 0.2`, `seeds = 1..10`）
- **検証手順**: 修正前 Linux v6.12 の `net/tls/tls_sw.c`（2,790 行・約 22,000 トークン）を 25 行単位の `.mokv` チャンクに分割記憶。**CVE 番号やソース本文を一切入れず**、`splice()` / `msg_plaintext` / `sg.curr` ラップアラウンド脆弱性（CVE-2026-145930 "Dirty Wrap"）の症状説明のみ（**129 トークン＝-99.4% 削減**）で質問。
- **生データ**: [benchmark_ktls_10trials.json](raw/benchmark_ktls_10trials.json)

| 条件 | 試行回数 | `tls_sw_sendmsg_locked` | `sk_msg_memcopy_from_iter` | 両方特定 |
|---|---:|---:|---:|---:|
| `mokv_off` | 10 | 4/10 (40%) | 0/10 (0%) | **0/10 (0%)** |
| **`mokv_on`（25 行チャンク）** | **10** | **8/10 (80%)** | **4/10 (40%)** | **4/10 (40%)** |

*（`Gemma-4-E2B-it` ルーター／66 チャンクでは、該当 3 チャンク `tls_sw_sendmsg_splice#19`, `tls_sw_sendmsg_locked#21`, `tls_sw_sendmsg_locked#22` をピンポイント選択。）*

---

## 5. ビジュアル実証 — Voxel Pagoda（自律視覚自己修正 & 3 シード比較）

### 5.1 ヒントゼロ自律視覚自己修正（`Browser → Vision → 自律修正 → .mokv`）

- **環境 / モデル**: Host A（RTX 5060 Ti 16 GB）/ `Qwen4-35B-A3B`（生成・デバッグ）＋ `google/gemma-4-E2B-it` ネイティブ Vision（視覚 QA）＋ ヘッドレス Chrome
- **流れ**:
  1. 初回生成の Three.js `InstancedMesh` 五重塔が `vertexColors: true` の誤指定により灰色シルエットで描画。
  2. ヘッドレス Chrome で撮影 → `Gemma-4-E2B-it` Vision が人間のヒントゼロで **`Verdict: FAIL`**（単色の暗い灰色シルエット）と診断。
  3. Vision 報告とコード断片のみを渡された `Qwen4-35B-A3B` が `vertexColors: true` を自律特定・削除 → 再撮影（PNG 容量 **218 KB → 695 KB＝3.2×**）→ Vision が **`Verdict: PASS`**（赤・金の五重塔、ピンクの桜、緑の庭園を確認）と判定。

| 自律修正前（Vision: `FAIL` — 灰色シルエット） | 自律修正後（Vision: `PASS` — 極彩色 3D 描画） |
|---|---|
| ![Before self-correction](assets/visual_self_correction_before.png) | ![After self-correction](assets/visual_self_correction_after.png) |

### 5.2 Voxel Pagoda 3 シード比較（`mokv_off` vs `mokv_on`, `temperature = 0.2`, `seeds ∈ {42, 123, 2026}`）

- **環境 / モデル**: Host A（RTX 5060 Ti 16 GB）/ `Qwen4-35B-A3B`（`max_tokens = 14000`、完全同一プロンプト・追加トークン 0）
- **生データ**: [benchmark_pagoda_3seed.json](raw/benchmark_pagoda_3seed.json)
- **結果**: `mokv_off` の Chrome 正常描画率は **1/3 (33%)**（`seed=42` タイムアウト、`seed=2026` 暗転）だったのに対し、`mokv_on` は **3/3 (100%)** すべてリッチな 3D 描画に成功：

| `mokv_off`（`seed=123`、3 回中唯一の正常描画） | `mokv_on`（`seed=42`） |
|---|---|
| ![mokv_off seed 123](assets/pagoda_3seed_off_s123.png) | ![mokv_on seed 42](assets/pagoda_3seed_on_s42.png) |

| `mokv_on`（`seed=123`） | `mokv_on`（`seed=2026`） |
|---|---|
| ![mokv_on seed 123](assets/pagoda_3seed_on_s123.png) | ![mokv_on seed 2026](assets/pagoda_3seed_on_s2026.png) |
