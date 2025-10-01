#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_ssl_training.sh \
#     --method simclr|mae|dino \
#     --bucket your-bucket \
#     --videos-prefix path/to/videos/ \
#     --grounding-prefix path/to/grounding/ \
#     --output /home/ec2-user/ssl_training/outputs/exp_name \
#     [--epochs 50 --batch-size 256 --workers 8 --lr 1e-4]
#
# Notes:
# - Activate your conda env before running:
#     conda activate ssl_env
# - Logs (stdout+stderr) are saved to: ${OUTPUT_DIR}/logs/train_${METHOD}_$(date +%Y%m%d_%H%M%S).log
# - Checkpoints are saved to: ${OUTPUT_DIR}/checkpoints/

ROOT_DIR="/home/ec2-user/ssl_training"
PYTHON="python"

# Defaults
METHOD="simclr"            # simclr | mae | dino
BUCKET=""
VIDEOS_PREFIX=""
GROUNDING_PREFIX=""        # optional
OUTPUT_DIR=""
EPOCHS="50"
WORKERS="8"
LR="1e-4"

# Method-specific defaults
BATCH_SIZE_SIMCLR="8"
BATCH_SIZE_MAE="8"
BATCH_SIZE_DINO="8"
IMAGE_SIZE="336"
S3_FPS="2"
S3_CROP_MODE="clip_center"
S3_SIZE="336"
GLOBAL_SIZE="336"
LOCAL_SIZE="96"
LOCAL_CROPS="6"

usage() {
  echo "Usage: $0 --method simclr|mae|dino --bucket B --videos-prefix P --output O [--grounding-prefix G] [--epochs N] [--workers N] [--lr LR] [--iters-per-epoch N] [--frames-per-video K] [--frames-strategy min|fixed]" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) METHOD="$2"; shift 2 ;;
    --bucket) BUCKET="$2"; shift 2 ;;
    --videos-prefix) VIDEOS_PREFIX="$2"; shift 2 ;;
    --grounding-prefix) GROUNDING_PREFIX="$2"; shift 2 ;;
    --output) OUTPUT_DIR="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --iters-per-epoch) ITERS_PER_EPOCH="$2"; shift 2 ;;
    --frames-per-video) FRAMES_PER_VIDEO="$2"; shift 2 ;;
    --frames-strategy) FRAMES_STRATEGY="$2"; shift 2 ;;
    --frames-selection) FRAMES_SELECTION="$2"; shift 2 ;;
    --delete-after-use) DELETE_AFTER_USE="1"; shift 1 ;;
    # Optional overrides
    --batch-size) BATCH_SIZE_SIMCLR="$2"; BATCH_SIZE_MAE="$2"; BATCH_SIZE_DINO="$2"; shift 2 ;;
    --image-size) IMAGE_SIZE="$2"; shift 2 ;;
    --s3-fps) S3_FPS="$2"; shift 2 ;;
    --s3-crop-mode) S3_CROP_MODE="$2"; shift 2 ;;
    --s3-size) S3_SIZE="$2"; shift 2 ;;
    --global-size) GLOBAL_SIZE="$2"; shift 2 ;;
    --local-size) LOCAL_SIZE="$2"; shift 2 ;;
    --local-crops) LOCAL_CROPS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; usage ;;
  esac
done

[[ -z "$BUCKET" || -z "$VIDEOS_PREFIX" || -z "$OUTPUT_DIR" ]] && usage

mkdir -p "$OUTPUT_DIR/logs"
LOG_FILE="$OUTPUT_DIR/logs/train_${METHOD}_$(date +%Y%m%d_%H%M%S).log"

echo "Launching $METHOD training..."
echo "Logs: $LOG_FILE"

# Unbuffered output for better tee behavior
STDBUF="stdbuf -oL -eL"

# Preflight dependency check (fail fast)
$PYTHON "$ROOT_DIR/scripts/preflight_check.py" || {
  echo "Preflight check failed. See above for missing packages." | tee -a "$LOG_FILE"
  exit 1
}

case "$METHOD" in
  simclr)
    CMD=(
      "$PYTHON" "$ROOT_DIR/train_simclr.py"
      --output_dir "$OUTPUT_DIR"
      --model ViT-L-14-336 --pretrained openai
      --batch_size "$BATCH_SIZE_SIMCLR" --epochs "$EPOCHS" --lr "$LR" --workers "$WORKERS" --image_size "$IMAGE_SIZE"
      --s3_bucket "$BUCKET" --s3_videos_prefix "$VIDEOS_PREFIX" --s3_cache_dir "/tmp/s3_video_cache" --s3_fps "$S3_FPS" --s3_crop_mode "$S3_CROP_MODE" --s3_size "$S3_SIZE"
    )
    if [[ -n "${ITERS_PER_EPOCH:-}" ]]; then CMD+=( --iters_per_epoch "$ITERS_PER_EPOCH" ); fi
    if [[ -n "${FRAMES_PER_VIDEO:-}" ]]; then CMD+=( --frames_per_video "$FRAMES_PER_VIDEO" ); fi
    if [[ -n "${FRAMES_STRATEGY:-}" ]]; then CMD+=( --frames_strategy "$FRAMES_STRATEGY" ); fi
    if [[ -n "${FRAMES_SELECTION:-}" ]]; then CMD+=( --frames_selection "$FRAMES_SELECTION" ); fi
    if [[ -n "${DELETE_AFTER_USE:-}" ]]; then CMD+=( --delete_after_use ); fi
    ;;
  mae)
    CMD=(
      "$PYTHON" "$ROOT_DIR/train_mae.py"
      --output_dir "$OUTPUT_DIR"
      --model ViT-L-14-336 --pretrained openai
      --batch_size "$BATCH_SIZE_MAE" --epochs "$EPOCHS" --lr "$LR" --workers "$WORKERS" --image_size "$IMAGE_SIZE" --mask_ratio 0.6
      --s3_bucket "$BUCKET" --s3_videos_prefix "$VIDEOS_PREFIX" --s3_cache_dir "/tmp/s3_video_cache" --s3_fps "$S3_FPS" --s3_crop_mode "$S3_CROP_MODE" --s3_size "$S3_SIZE"
    )
    if [[ -n "${ITERS_PER_EPOCH:-}" ]]; then CMD+=( --iters_per_epoch "$ITERS_PER_EPOCH" ); fi
    if [[ -n "${FRAMES_PER_VIDEO:-}" ]]; then CMD+=( --frames_per_video "$FRAMES_PER_VIDEO" ); fi
    if [[ -n "${FRAMES_STRATEGY:-}" ]]; then CMD+=( --frames_strategy "$FRAMES_STRATEGY" ); fi
    if [[ -n "${FRAMES_SELECTION:-}" ]]; then CMD+=( --frames_selection "$FRAMES_SELECTION" ); fi
    if [[ -n "${DELETE_AFTER_USE:-}" ]]; then CMD+=( --delete_after_use ); fi
    ;;
  dino)
    CMD=(
      "$PYTHON" "$ROOT_DIR/train_dino.py"
      --output_dir "$OUTPUT_DIR"
      --model ViT-L-14-336 --pretrained openai
      --batch_size "$BATCH_SIZE_DINO" --epochs "$EPOCHS" --lr "$LR" --workers "$WORKERS"
      --global_size "$GLOBAL_SIZE" --local_size "$LOCAL_SIZE" --local_crops "$LOCAL_CROPS" --temporal_window 0 --temporal_neighbors 0 --temporal_local_crops 0 --out_dim 8192
      --s3_bucket "$BUCKET" --s3_videos_prefix "$VIDEOS_PREFIX" --s3_cache_dir "/tmp/s3_video_cache" --s3_fps "$S3_FPS" --s3_crop_mode "$S3_CROP_MODE" --s3_size "$S3_SIZE"
    )
    if [[ -n "${ITERS_PER_EPOCH:-}" ]]; then CMD+=( --iters_per_epoch "$ITERS_PER_EPOCH" ); fi
    if [[ -n "${FRAMES_PER_VIDEO:-}" ]]; then CMD+=( --frames_per_video "$FRAMES_PER_VIDEO" ); fi
    if [[ -n "${FRAMES_STRATEGY:-}" ]]; then CMD+=( --frames_strategy "$FRAMES_STRATEGY" ); fi
    if [[ -n "${FRAMES_SELECTION:-}" ]]; then CMD+=( --frames_selection "$FRAMES_SELECTION" ); fi
    if [[ -n "${DELETE_AFTER_USE:-}" ]]; then CMD+=( --delete_after_use ); fi
    ;;
  *)
    echo "Unknown method: $METHOD" >&2; exit 1 ;;
esac

if [[ -n "$GROUNDING_PREFIX" ]]; then
  CMD+=( --grounding_results_prefix "$GROUNDING_PREFIX" )
fi

(
  echo "Command: ${CMD[*]}"
  ${STDBUF} "${CMD[@]}"
) 2>&1 | tee "$LOG_FILE"

echo "Done. Checkpoints: $OUTPUT_DIR/checkpoints, Log: $LOG_FILE"


