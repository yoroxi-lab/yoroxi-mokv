# CLI・REPL・モデル移行・C++ 連携ガイド

[English (cli_guide.md)](cli_guide.md) | [README へ戻る](../README.ja.md)

本ガイドでは、`mokv` の全 CLI コマンド、モデル直結コーディング REPL、`.mokv` バイナリ検査、モデル間移行、およびネイティブ C++ 連携（`yoroxi-mokv-llama-example`）の手順をまとめています。

---

## 1. モデル直結・折り畳みコーディング REPL（サーバー不要）

`read` / `write` / `edit` / `ls` / `grep` の結果を即座に `.mokv` へ折り畳み、プロンプトには `file_id`・パス・更新日時と直近数ターンだけを残して会話できます：

```bash
# GPU なしのモック体験
mokv repl --mock --workspace .

# 実モデル直結（OpenAI API サーバー不要）
mokv repl --model Qwen/Qwen3.5-0.8B --quant int4 --workspace ./my_project
```

---

## 2. スタンドアロン OpenAI 互換サーバー（`mokv serve`）

外部 Web フレームワーク依存ゼロ（標準ライブラリ `ThreadingHTTPServer`）で `/v1/chat/completions`（ストリーミング対応）と `/v1/mokv/{remember,list,forget,route-debug}` を提供します：

```bash
# GPU なしのモック動作テスト
mokv serve --mock --store ./work/demo_store --port 8080

# 実モデル（HuggingFace）での起動
mokv serve --model Qwen/Qwen3.5-0.8B --quant int4 --store ./work/qwen_store --port 8080
```

---

## 3. CLI サブコマンド一覧（`mokv`）

```bash
# ファイル・ディレクトリ・インラインテキストを .mokv 記憶化
mokv remember ./src --endpoint http://127.0.0.1:8080 --namespace project_a
mokv remember --endpoint http://127.0.0.1:8080 --text "struct SessionConfig { uint16_t max_retries = 4; };" --source session.hpp

# 記憶の一覧表示
mokv list --store ./work/demo_store

# .mokv バイナリのヘッダ・メタデータ詳細確認
mokv inspect /path/to/store/<model_identify>/ab/cd/abcd....mokv

# ルーティング判定（IDF / Z 値 / MMR / Hysteresis）の可視化
mokv route-debug "SessionConfig の max_retries の型は？" --store ./work/demo_store

# 記憶の完全削除（即時忘却）
mokv forget <mem_id> --store ./work/demo_store
```

---

## 4. モデル切替時の記憶移行（`export` / `import`）

`.mokv` バイナリは `model_identify`（SHA-256）で元モデルに厳格バインドされています。モデルを切り替える際は、ポータブルな UTF-8 サイドカーからエクスポートして新モデルで再エンコードします：

```bash
mokv export --store ./work/old_store -o memories.jsonl
mokv import memories.jsonl --model google/gemma-4-E2B-it --store ./work/new_store
```

---

## 5. デモ＆テスト実行

```bash
python scripts/demo_coding_recall.py
python scripts/verify_format_compat.py
pytest
```

---

## 6. オプション：高速なネイティブ C++ で試す（`yoroxi-mokv-llama-example`）

ネイティブ GPU 速度（`80〜490 tok/s`）や GGUF モデル（4B〜30B 等）で試す場合は、上流 `llama.cpp` パッチ不要の [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) を利用できます：

```bash
git clone --recursive https://github.com/yoroxi-lab/yoroxi-mokv-llama-example.git
cd yoroxi-mokv-llama-example
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target mokv-llama -j

# 5 ステップ動作確認 & C++ 3 条件ベンチマーク
./build/mokv-llama --model /path/to/model.gguf --demo
./build/mokv-llama --model /path/to/model.gguf --bench
```
