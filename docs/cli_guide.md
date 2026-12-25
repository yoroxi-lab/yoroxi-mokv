# CLI, REPL, Model Migration & C++ Guide

[日本語版 (cli_guide.ja.md)](cli_guide.ja.md) | [Back to README](../README.md)

This guide covers all `mokv` CLI commands, the direct-model coding REPL, `.mokv` inspection, cross-model migration, and optional native C++ testing via `yoroxi-mokv-llama-example`.

---

## 1. Direct-Model Folded-Evidence Coding REPL (No HTTP Server Needed)

`mokv repl` immediately folds `read` / `write` / `edit` / `ls` / `grep` outputs into `.mokv` files while keeping only compact metadata stubs (`file_id`, path, timestamp) plus recent turns in the prompt:

```bash
# Zero-GPU mock mode
mokv repl --mock --workspace .

# Direct HuggingFace model
mokv repl --model Qwen/Qwen3.5-0.8B --quant int4 --workspace ./my_project
```

---

## 2. Standalone OpenAI-Compatible Server (`mokv serve`)

Zero web-framework dependencies (stdlib `ThreadingHTTPServer`), exposing `/v1/chat/completions` (streaming & non-streaming) and `/v1/mokv/{remember,list,forget,route-debug}`:

```bash
# Zero-GPU mock server
mokv serve --mock --store ./work/demo_store --port 8080

# Real HuggingFace model
mokv serve --model Qwen/Qwen3.5-0.8B --quant int4 --store ./work/qwen_store --port 8080
```

---

## 3. CLI Subcommands (`mokv`)

```bash
# Ingest a file, directory, or inline text into .mokv
mokv remember ./src --endpoint http://127.0.0.1:8080 --namespace project_a
mokv remember --endpoint http://127.0.0.1:8080 --text "struct SessionConfig { uint16_t max_retries = 4; };" --source session.hpp

# List stored memories
mokv list --store ./work/demo_store

# Inspect any .mokv binary header & metadata
mokv inspect /path/to/store/<model_identify>/ab/cd/abcd....mokv

# Debug router decisions (IDF / z-score / MMR / Hysteresis)
mokv route-debug "What is the type of max_retries in SessionConfig?" --store ./work/demo_store

# Instant exact unlearning
mokv forget <mem_id> --store ./work/demo_store
```

---

## 4. Migrate Memories Across Models (`export` / `import`)

Each `.mokv` binary is strictly bound to its originating model via `model_identify` (SHA-256). When switching models, export the portable UTF-8 sidecar records and re-encode them for the new model:

```bash
mokv export --store ./work/old_store -o memories.jsonl
mokv import memories.jsonl --model google/gemma-4-E2B-it --store ./work/new_store
```

---

## 5. Demos & Test Suite

```bash
python scripts/demo_coding_recall.py
python scripts/verify_format_compat.py
pytest
```

---

## 6. Optional: Fast Native C++ Testing (`yoroxi-mokv-llama-example`)

For native GPU speed (`80–490 tok/s`) and GGUF models (4B–30B), use the zero-patch upstream `llama.cpp` integration in [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example):

```bash
git clone --recursive https://github.com/yoroxi-lab/yoroxi-mokv-llama-example.git
cd yoroxi-mokv-llama-example
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target mokv-llama -j

# 5-step verification & 3-way C++ benchmark
./build/mokv-llama --model /path/to/model.gguf --demo
./build/mokv-llama --model /path/to/model.gguf --bench
```
