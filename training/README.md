# Qwen3.5-9B Training & Evaluation Toolkit (M3 36 GB / MLX)

This directory contains a complete, compiler-verified training and evaluation pipeline for teaching **Qwen3.5-9B-4bit** the v0.1 Prefix DSL (Path 1 via `mlx-lm`) and bridging our **520-byte Rust `VocabMask`** into MLX/Python (Path 2).

## Files

| File | Purpose |
|---|---|
| [`../examples/gen_dataset.rs`](../examples/gen_dataset.rs) | Generates compiler-verified, grammar-verified, VM-executed datasets across 14 task families |
| [`lora_config.yaml`](./lora_config.yaml) | `mlx-lm` QLoRA config tuned for `Qwen3.5-9B-4bit` on a 36 GB M3 MacBook Pro (`grad_checkpoint: true`, `mask_prompt: true`) |
| [`train_mlx.sh`](./train_mlx.sh) | One-command dataset build + `--smoke` (5-step RAM/DeltaNet check) or full LoRA training |
| [`eval_model.py`](./eval_model.py) | Evaluates base vs. LoRA models directly through `prefix-compiler check` + `run` (reports Compile %, VM Pass@1, mean IR tokens) |
| [`prefix_mask.py`](./prefix_mask.py) | Zero-dependency `ctypes` binding to `libprefix_compiler.{dylib,so}` exposing the 520-byte L1-cache `VocabMask` to Python/MLX |

---

## Quick Start on a 36 GB M3 MacBook Pro

### 1. Install MLX (latest recommended for Qwen3.5 Gated DeltaNet layers)
```bash
pip install -U mlx mlx-lm
```

### 2. Generate a 100%-Verified Dataset & Sanity-Check the Eval Harness
```bash
cargo build --release
cargo run --release --example gen_dataset -- --out training/data --count 2000

# Verify 100% pass@1 on ground-truth solutions through the Rust compiler + VM:
python3 training/eval_model.py --backend gold
```

This writes:
- `training/data/{train,valid,test}.jsonl` — `mlx-lm` chat JSONL (Path 1: English DSL)
- `training/data/{ir_train,ir_valid,eval_suite}.jsonl` — paired `(prompt, dsl, flat_ir, vocab_ids, test_driver, expected_stdout)` (Path 2 + automated eval)

### 3. Measure Base Qwen3.5-9B-4bit Before Training
```bash
python3 training/eval_model.py \
  --backend mlx \
  --model mlx-community/Qwen3.5-9B-4bit \
  --limit 50
```
*(Or point `--backend openai --base-url http://127.0.0.1:8080/v1` at `mlx_lm.server`, Ollama, or LM Studio.)*

### 4. Run a 5-Step Smoke Test, Then Full QLoRA Fine-Tune
```bash
./training/train_mlx.sh --smoke
./training/train_mlx.sh
```

### 5. Re-Evaluate With the Trained Adapter
```bash
python3 training/eval_model.py \
  --backend mlx \
  --model mlx-community/Qwen3.5-9B-4bit \
  --adapter-path training/adapters/qwen35-9b-plang \
  --limit 50
```

---

## Path 2: Using the 520-Byte `VocabMask` in Python / MLX

```python
import mlx.core as mx
from training.prefix_mask import PrefixMaskDecoder

dec = PrefixMaskDecoder(num_user_fns=4, num_strs=8, num_keys=8, num_user_types=2)
mask = mx.array(dec.allowed_bool_mask())         # shape [4120]
masked_logits = mx.where(mask, ir_logits, -1e9)  # 100% grammar-valid next token
next_id = int(mx.argmax(masked_logits).item())
dec.feed(next_id)
```

Verify the FFI bridge anytime with:
```bash
cargo build --release && python3 training/prefix_mask.py
```
