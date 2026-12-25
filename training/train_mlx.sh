#!/usr/bin/env bash
set -euo pipefail

# One-command training launcher for Qwen3.5-9B-4bit on Apple Silicon (M3 36 GB).
# Usage:
#   ./training/train_mlx.sh             # generate 5800 verified examples + full LoRA run
#   ./training/train_mlx.sh --smoke     # quick 5-step backward-pass / memory smoke test
#   COUNT=11600 ./training/train_mlx.sh # custom dataset size (multiples of 290 recommended)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COUNT="${COUNT:-5800}"
MODEL="${MODEL:-mlx-community/Qwen3.5-9B-4bit}"

echo "==> Step 1: Building release compiler & generating ${COUNT} VM-verified examples..."
cargo build --release
cargo run --release --example gen_dataset -- --out training/data --count "$COUNT"

if ! command -v mlx_lm.lora >/dev/null 2>&1 && ! python3 -m mlx_lm.lora --help >/dev/null 2>&1; then
  echo ""
  echo "ERROR: mlx-lm is not installed in this Python environment."
  echo "Install the latest mlx-lm on your MacBook Pro with:"
  echo "  pip install -U mlx mlx-lm"
  exit 1
fi

if [[ "${1:-}" == "--smoke" ]]; then
  echo "==> Step 2: Running 5-step Qwen3.5-9B MLX smoke test (checks DeltaNet backward pass + RAM)..."
  python3 -m mlx_lm.lora \
    --config training/lora_config.yaml \
    --model "$MODEL" \
    --iters 5 \
    --steps-per-report 1 \
    --steps-per-eval 5 \
    --val-batches 2 \
    --adapter-path training/adapters/smoke
  echo "==> Smoke test succeeded!"
else
  echo "==> Step 2: Starting QLoRA fine-tuning on ${MODEL}..."
  python3 -m mlx_lm.lora \
    --config training/lora_config.yaml \
    --model "$MODEL"
  echo "==> Done! Evaluate full & hard holdout suites with:"
  echo "  python3 training/eval_model.py --backend mlx --model \"$MODEL\" --adapter-path training/adapters/qwen35-9b-plang"
  echo "  python3 training/eval_model.py --backend mlx --model \"$MODEL\" --adapter-path training/adapters/qwen35-9b-plang --eval-file training/data/eval_hard.jsonl"
fi
