## Quick guide: Train SSL models, watch loss, and save to S3

### 0) Setup on EC2

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Ensure AWS is configured (role or keys)
aws sts get-caller-identity
```

Preflight dependency check before training:
```bash
python scripts/preflight_check.py
```

### 1) Prepare frames

Option A: Extract locally (recommended to reduce redundancy)
```bash
python scripts/extract_frames.py \
  --input_dir data/videos \
  --output_dir data/frames_clip336 \
  --fps 2 \
  --crop_mode clip_center \
  --size 336 \
  --num_workers 8
```

Option B: Stream from S3 in custom code (SimCLR/MAE/DINO loaders are in `datasets/s3_ssl_iterable.py`).

Example: Train directly from S3 (filtered by grounding results)
```bash
python train_simclr.py \
  --output_dir outputs/simclr_vitl14_336 \
  --model ViT-L-14-336 \
  --pretrained openai \
  --batch_size 256 \
  --epochs 50 \
  --lr 1e-4 \
  --workers 8 \
  --image_size 336 \
  --s3_bucket your-bucket \
  --s3_videos_prefix path/to/videos/ \
  --grounding_results_prefix path/to/grounding/  # contains files like video_id.mp4_results.json
```

Flags available for streaming: `--s3_bucket`, `--s3_videos_prefix`, `--s3_cache_dir`, `--s3_fps`, `--s3_crop_mode`, `--s3_size`, `--grounding_results_prefix`.

Fixed epoch length (iterable loaders):
- DINO already supports `--iters_per_epoch`.
- SimCLR/MAE now support `--iters_per_epoch` too.

Examples:
```bash
# SimCLR, run 1200 steps per epoch
python train_simclr.py ... --iters_per_epoch 1200

# MAE, run 800 steps per epoch
python train_mae.py ... --iters_per_epoch 800
```

For DINO with S3 (iterable loader), set steps per epoch explicitly:
```bash
python train_dino.py \
  --output_dir outputs/dino_vitl14_336 \
  --model ViT-L-14-336 --pretrained openai \
  --batch_size 64 --epochs 50 --lr 5e-5 --workers 8 \
  --global_size 336 --local_size 96 --local_crops 6 \
  --s3_bucket your-bucket --s3_videos_prefix path/to/videos/ \
  --grounding_results_prefix path/to/grounding/ \
  --iters_per_epoch 1000
```

### 2) Train SimCLR (image-based)

```bash
python train_simclr.py \
  --frames_dir data/frames_clip336 \
  --output_dir outputs/simclr_vitl14_336 \
  --model ViT-L-14-336 \
  --pretrained openai \
  --batch_size 256 \
  --epochs 50 \
  --lr 1e-4 \
  --workers 8 \
  --image_size 336
```

Artifacts: `outputs/simclr_vitl14_336/checkpoints/last.pt` (and periodic `epoch_*.pt`).

### 2b) Train MAE / SimMIM (image-based masked reconstruction)

```bash
python train_mae.py \
  --frames_dir data/frames_clip336 \
  --output_dir outputs/mae_vitl14_336 \
  --model ViT-L-14-336 \
  --pretrained laion2b_s32b_b82k \
  --batch_size 128 \
  --epochs 50 \
  --lr 5e-5 \
  --workers 8 \
  --image_size 336 \
  --mask_ratio 0.6
```

Artifacts: `outputs/mae_vitl14_336/checkpoints/last.pt` (and periodic `epoch_*.pt`).

### 3) Train DINO (image-based, multi-crop, optional temporal neighbors)

```bash
python train_dino.py \
  --frames_dir data/frames_clip336 \
  --output_dir outputs/dino_vitl14_336 \
  --model ViT-L-14-336 \
  --pretrained laion2b_s32b_b82k \
  --batch_size 64 \
  --epochs 50 \
  --lr 5e-5 \
  --workers 8 \
  --global_size 336 \
  --local_size 96 \
  --local_crops 6 \
  --temporal_window 0 \
  --temporal_neighbors 0 \
  --temporal_local_crops 0 \
  --out_dim 8192
```

Artifacts: `outputs/dino_vitl14_336/checkpoints/last.pt` (and periodic `epoch_*.pt`).

Note: Set temporal flags (>0) to add neighbor-frame local crops for the student if desired.

### 4) Monitor training loss

- Console (TQDM): Each script prints running loss per epoch.
- Save logs to file:
  - Linux: `python train_simclr.py ... 2>&1 | tee logs/simclr_train.log`
  - PowerShell: `python train_simclr.py ... *>&1 | Tee-Object -FilePath logs\simclr_train.log`
- Optional: Use a terminal multiplexer (tmux/screen) to keep jobs alive.

### 5) Upload trained models to S3

Target bucket/prefix: `s3://veesion-data-analyses/sandbox/mohammed`

```bash
# SimCLR
aws s3 sync outputs/simclr_vitl14_336 s3://veesion-data-analyses/sandbox/mohammed/simclr_vitl14_336

# MAE
aws s3 sync outputs/mae_vitl14_336 s3://veesion-data-analyses/sandbox/mohammed/mae_vitl14_336

# DINO
aws s3 sync outputs/dino_vitl14_336 s3://veesion-data-analyses/sandbox/mohammed/dino_vitl14_336
```

Tip: Re-run `aws s3 sync ...` after longer trainings to push updated checkpoints.

### 6) (Optional) Evaluate frozen features

```bash
python eval_linear.py \
  --train_dir data/cls_train \
  --val_dir data/cls_val \
  --num_classes 2 \
  --model ViT-L-14-336 \
  --pretrained laion2b_s32b_b82k \
  --ssl_ckpt outputs/dino_vitl14_336/checkpoints/last.pt \
  --batch_size 128 \
  --epochs 10 \
  --lr 1e-3
```

Outputs: `outputs/eval_linear/best_linear.pt` with best metrics.

### Notes

- If OOM, reduce `--batch_size`, or increase `--accumulate_steps` where available, and lower number of local crops for DINO.
- Keep image normalization and sizes consistent with CLIP (already handled in code) and LLaVA-Next (336px).
- You can resume training with `--resume <path_to_checkpoint.pt>` when supported.
- Optional S3 streaming dataloaders for SSL live under `datasets/s3_ssl_iterable.py`.


