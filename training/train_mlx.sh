#!/usr/bin/env bash
set -euo pipefail

# One-command training launcher for Qwen3.5-4B (or 9B) on Apple Silicon via mlx-lm.
# Usage:
#   ./training/train_mlx.sh                     # generate 8600 verified examples + full LoRA run
#   ./training/train_mlx.sh --smoke             # 4-step smoke test (exercises backward + AdamW update + val + save)
#   SKIP_GEN=1 ./training/train_mlx.sh --smoke  # reuse existing training/data
#   COUNT=17200 ./training/train_mlx.sh         # custom dataset size (multiples of 430 recommended)
#   MODEL=mlx-community/Qwen3.5-4B-MLX-8bit ./training/train_mlx.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COUNT="${COUNT:-8600}"
CONFIG="${CONFIG:-training/lora_config.yaml}"
MODEL="${MODEL:-mlx-community/Qwen3.5-4B-MLX-4bit}"
ADAPTER_PATH="${ADAPTER_PATH:-training/adapters/qwen35-4b-plang}"
SKIP_GEN="${SKIP_GEN:-0}"

SMOKE=0
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --smoke) SMOKE=1 ;;
    --skip-gen) SKIP_GEN=1 ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

if [[ "$SKIP_GEN" != "1" ]] || [[ ! -f training/data/train.jsonl ]]; then
  echo "==> Step 1: Building release compiler & generating ${COUNT} VM-verified examples..."
  cargo build --release
  cargo run --release --example gen_dataset -- --out training/data --count "$COUNT"
else
  echo "==> Step 1: Skipping dataset generation (SKIP_GEN=1, reusing training/data/train.jsonl)"
fi

if command -v mlx_lm.lora >/dev/null 2>&1; then
  MLX_LORA=(mlx_lm.lora)
elif python3 -m mlx_lm lora --help >/dev/null 2>&1; then
  MLX_LORA=(python3 -m mlx_lm lora)
elif python3 -m mlx_lm.lora --help >/dev/null 2>&1; then
  MLX_LORA=(python3 -m mlx_lm.lora)
else
  echo ""
  echo "ERROR: mlx-lm is not installed in this Python environment."
  echo "Install the latest mlx-lm (>= 0.32 recommended for Qwen3.5) on your Mac with:"
  echo "  pip install -U mlx mlx-lm"
  exit 1
fi

if [[ "$SMOKE" == "1" ]]; then
  echo "==> Step 2: Running 4-step Qwen3.5 MLX smoke test (2 AdamW updates, checks DeltaNet backward + RAM + save)..."
  "${MLX_LORA[@]}" \
    --config "$CONFIG" \
    --model "$MODEL" \
    --iters 4 \
    --grad-accumulation-steps 2 \
    --steps-per-report 1 \
    --steps-per-eval 4 \
    --save-every 4 \
    --val-batches 2 \
    --adapter-path training/adapters/smoke \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  echo "==> Smoke test succeeded!"
else
  echo "==> Step 2: Starting QLoRA fine-tuning on ${MODEL} (adapter -> ${ADAPTER_PATH})..."
  "${MLX_LORA[@]}" \
    --config "$CONFIG" \
    --model "$MODEL" \
    --adapter-path "$ADAPTER_PATH" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  echo "==> Done! Evaluate full & hard holdout suites with:"
  echo "  python3 training/eval_model.py --backend mlx --model \"$MODEL\" --adapter-path \"$ADAPTER_PATH\""
  echo "  python3 training/eval_model.py --backend mlx --model \"$MODEL\" --adapter-path \"$ADAPTER_PATH\" --eval-file training/data/eval_hard.jsonl"
fi
