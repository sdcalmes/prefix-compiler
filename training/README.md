# Qwen3.5-4B / 9B Training & Evaluation Toolkit (Apple Silicon / MLX)

This directory contains a complete, compiler-verified training and evaluation pipeline for teaching **Qwen3.5-4B-MLX-4bit** (or **8bit** / **9B-4bit**) the v0.1 Prefix DSL (Path 1 via `mlx-lm`) and bridging our **520-byte Rust `VocabMask`** into MLX/Python (Path 2).

## Files

| File | Purpose |
|---|---|
| [`../examples/gen_dataset.rs`](../examples/gen_dataset.rs) | Generates compiler-verified, grammar-verified, 100%-unique, VM-executed datasets across **43 task families** (including 4 multi-file families) |
| [`lora_config.yaml`](./lora_config.yaml) | `mlx-lm` QLoRA config tuned for `Qwen3.5-4B-MLX-4bit` (`scale: 2.0`, `adamw` with `bias_correction: true`, `grad_checkpoint: true`, `mask_prompt: true`, `max_seq_length: 2560`, `iters: 6880` = 1.0 epoch / 860 updates) |
| [`train_mlx.sh`](./train_mlx.sh) | One-command dataset build (default `8,600` samples) + `--smoke` (4-step / 2-update DeltaNet check) or full LoRA training (`SKIP_GEN=1` to reuse data) |
| [`eval_model.py`](./eval_model.py) | Evaluates base vs. LoRA models directly through `prefix-compiler check` + `run` with Qwen3.5 `</think>` stripping, `--no-thinking`, deterministic `make_sampler`, multi-file unpacking (`# === file: ... ===`), `min_files` enforcement, timeout guards, JSONL logging (`--save-results`), and an automatic loopback HTTP mock server for `http.fetch` tasks |
| [`prefix_mask.py`](./prefix_mask.py) | Zero-dependency `ctypes` binding to `libprefix_compiler.{dylib,so}` exposing the 520-byte L1-cache `VocabMask` to Python/MLX |

---

## Dataset Coverage (43 Families, 8,600 Globally Unique Samples)

Every generated example is compiled (`compile` or multi-file `compile_file`), verified token-by-token against the 520-byte `VocabMask`, deduplicated globally across `train` / `valid` / `test` (0 cross-split leakage), and executed live in the VM against its hidden test driver:

- **Easy (7 families, 1,400 samples):** `math`, `find_opt`, `pipe`, `concat`, `strings`, `clamp_sqrt`, `seq_utils`
- **Medium (19 families, 3,800 samples):** `handler`, `dict`, `closure_box`, `loops`, `match_type`, `try_catch`, `recursion`, `json`, `http_routes`, `records_merge`, `defer_try`, `while_slice`, `bitwise`, `collections_chars` (`pop`, `del`, `chr`, `ord`, `str.lines`), `fs_ops` (`fs.mkdir`, `fs.stat`, `fs.remove`, `fs.write_bytes`, `fs.read_bytes`), `http_patch_url` (`url.encode`, `url.decode`, >31-item table literals, `patch` routes + `http.use` middleware), `hash_set` (`set` `T:11`, `set.add`, `set.del`, `set.union`, `set.inter`, `set.diff`, `match ... set ->`), `net_tcp` (`net.tcp_listen`, `net.tcp_accept`, `net.tcp_connect`, `net.read`, `net.write`, `net.close`), `regex_nfa` (`re.compile`, `re.match`, `re.find`, `re.find_all`, `re.replace`)
- **Hard (17 families, 3,400 samples):**
  - `fold_group` — `fold`, `any`, `all`, `group`, `vals`
  - `concurrency` — parallel `task.all` and `task.race` with comma-separated zero-arg closures
  - `http_fetch` — real GET/POST/header/JSON `http.fetch` + parallel `task.all` fan-out (live-verified via embedded loopback HTTP mock server)
  - `cli_proc` — subprocess execution (`proc.run` with `env`/`stdin`, `proc.exit`, `str.lines`)
  - `bytes_binary` — packed `bytes` (`T:10`), `bytes.new`/`from_str`/`to_str`, RFC 4648 base64, hex, binary magic headers, in-place XOR buffers, and `match ... bytes ->`
  - `bytes_buffers_endian` — bulk in-place `bytes.extend`, zero-copy `bytes.index_from`, `bytes.fill`, `bytes.copy_into`, endian `bytes.u16_be`/`u32_be`/`u16_le`/`u32_le`/`push_u16_be`/`push_u32_be`/`push_u16_le`/`push_u32_le`, `list.fill`, `ushr`, hex/binary/separator literals (`0xFF`, `0b1010_0101`, `1_000`), `for _ in 0..n`, and `{buf: bytes.new 0}`
  - `module_consts` — single-file and multi-file once-initialized `const` / `pub const` lookup tables (`bytes.hex_dec`, `re.compile`, `list.fill`, helper-initialized constants) across `use` module boundaries
  - `zlib_checksums_multipart` — RFC 1950/1951/1952 compression (`zlib.compress`/`decompress`/`deflate`/`inflate`/`gzip`/`gunzip`), IEEE CRC-32 & Adler-32 checksum framing (`crypto.crc32`, `crypto.adler32`), and RFC 7578 `http.parse_multipart` binary upload extraction
  - `http_server_query_lifecycle` — `url.parse_query`, non-blocking `http.start "127.0.0.1" 0` / `srv.close()` / `http.close srv`, live `req.query_params` + `atom` counters, and live `req.multipart` upload endpoints
  - `math_crypto` — transcendental math (`sin`, `cos`, `atan2`, `log`, `exp`, `rand`), SHA-256 fingerprints, HMAC-SHA256 webhook verification with `crypto.eq`, and `crypto.random_bytes` nonces
  - `shared_concurrency` — thread-safe `chan` (`T:12`) producer/consumer pipelines, lock-safe `atom` (`T:13`) parallel counters (`atom.swap`), and `task.timeout` deadline cancellation
  - `bugfix` — code-repair tasks across 5 common v0.1 DSL bug classes
  - `refactor` — imperative loop-to-pipeline refactoring tasks
  - `multi_fn_app` — 25–55 line multi-function micro-programs (mini document store, token-bucket rate limiter, log error-latency aggregator, directed-graph BFS, stack-based RPN evaluator)
  - `multi_file_arch` — scaffold 2–3 cohesive `.plang` modules from scratch (`pub fn` / `pub type` vs. private helpers, 3-file diamond imports, layered `store` + `analytics` + `main`)
  - `multi_file_consume` — given 1–2 existing `.plang` modules in the prompt, write `main.plang` consuming only their exported `pub` surface
  - `multi_file_refactor` — split a single-file monolith into clean modules or fix cross-file visibility (`pub`) and missing `use` / module-qualifier bugs

---

## Quick Start on Apple Silicon (Qwen3.5-4B)

### 1. Install MLX (`mlx-lm >= 0.32` recommended for Qwen3.5 Gated DeltaNet)
```bash
pip install -U mlx mlx-lm
```

### 2. Generate the 8,600-Sample Verified Dataset & Sanity-Check the Eval Harness
```bash
cargo build --release
cargo run --release --example gen_dataset -- --out training/data --count 8600

# Verify 100% Pass@1 on ground-truth solutions (full suite + hard holdout):
python3 training/eval_model.py --backend gold
python3 training/eval_model.py --backend gold --eval-file training/data/eval_hard.jsonl
```

This writes:
- `training/data/{train,valid,test}.jsonl` — `mlx-lm` chat JSONL (`6,880` / `860` / `860`, Path 1: English DSL)
- `training/data/{ir_train,ir_valid,eval_suite}.jsonl` — paired `(category, difficulty, task_type, entry_file, min_files, context_files, prompt, dsl, flat_ir, vocab_ids, test_driver, expected_stdout)` (Path 2 + automated eval)
- `training/data/eval_hard.jsonl` — dedicated `~350`-task hard holdout suite (including 70+ multi-file holdout tasks)

### 3. Measure Base Qwen3.5-4B Before Training
Pass `--no-thinking` when evaluating the **untrained** base model so it does not spend `max_tokens` on chain-of-thought before emitting DSL code:
```bash
python3 training/eval_model.py \
  --backend mlx \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --no-thinking \
  --limit 43 \
  --save-results training/results/base_4b.jsonl
```
*(Or point `--backend openai --base-url http://127.0.0.1:8080/v1` at `mlx_lm.server`, Ollama, or LM Studio.)*

### 4. Run a 4-Step Smoke Test, Then Full QLoRA Fine-Tune
```bash
./training/train_mlx.sh --smoke
SKIP_GEN=1 ./training/train_mlx.sh
```
For a faster pilot test (e.g. 1/4 epoch = 1,720 micro-steps / 215 updates), pass extra `mlx_lm` flags directly:
```bash
SKIP_GEN=1 ./training/train_mlx.sh --iters 1720
```
To train an 8-bit 4B or 9B variant instead, override `MODEL` and `ADAPTER_PATH`:
```bash
SKIP_GEN=1 MODEL=mlx-community/Qwen3.5-4B-MLX-8bit ADAPTER_PATH=training/adapters/qwen35-4b-8bit-plang ./training/train_mlx.sh
```

> **Qwen3.5 MLX tips:**
> - In `mlx-lm`, `lora_parameters.scale` is `alpha / rank` (not `lora_alpha`). `lora_config.yaml` uses `rank: 16, scale: 2.0` + `peak lr: 1.0e-4` (`scale * lr = 2.0e-4`) and `adamw` with `bias_correction: true`.
> - If a long run hits `[metal::malloc] Resource limit (499000) exceeded` on an older MLX build, upgrade `mlx`/`mlx-lm` or run with `MLX_DISABLE_COMPILE=1`.

### 5. Re-Evaluate With the Trained Adapter
Omit `--no-thinking` for adapters trained via `mlx-lm` `ChatDataset` so the prompt template matches training (`eval_model.py` automatically strips the leading `</think>` tag):
```bash
python3 training/eval_model.py \
  --backend mlx \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --adapter-path training/adapters/qwen35-4b-plang \
  --save-results training/results/lora_4b.jsonl

# Hard holdout breakdown:
python3 training/eval_model.py \
  --backend mlx \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --adapter-path training/adapters/qwen35-4b-plang \
  --eval-file training/data/eval_hard.jsonl
```

---

## Path 2: Using the 520-Byte `VocabMask` in Python / MLX

```python
import mlx.core as mx
from training.prefix_mask import PrefixMaskDecoder

with PrefixMaskDecoder(num_user_fns=4, num_strs=8, num_keys=8, num_user_types=2) as dec:
    mask = mx.array(dec.allowed_bool_mask())         # shape [4120]
    masked_logits = mx.where(mask, ir_logits, -1e9)  # 100% grammar-valid next token
    next_id = int(mx.argmax(masked_logits).item())
    dec.feed(next_id)
```

Verify the FFI bridge anytime with:
```bash
cargo build --release && python3 training/prefix_mask.py
```
