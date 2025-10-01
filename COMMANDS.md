## SSL Training Commands (Launcher)

Replace placeholders: BUCKET, VIDEOS_PREFIX, GROUNDING_PREFIX, OUTPUT_DIR.

### Preflight (optional)
```bash
conda activate ssl_env
python /home/ec2-user/ssl_training/scripts/preflight_check.py
```

### SimCLR – fps sampling
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method simclr \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/simclr_vitl14_336 \
  --epochs 50 --workers 8 --lr 1e-4
```

Fixed steps per epoch (optional):
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh ... --iters-per-epoch 1200
```

### SimCLR – fixed frames per video
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method simclr \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/simclr_vitl14_336 \
  --epochs 50 --workers 8 --lr 1e-4 \
  --frames-per-video 16 --frames-strategy min
```

### MAE – fps sampling
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method mae \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/mae_vitl14_336 \
  --epochs 50 --workers 8 --lr 5e-5
```

Fixed steps per epoch (optional):
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh ... --iters-per-epoch 800
```

### MAE – fixed frames per video
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method mae \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/mae_vitl14_336 \
  --epochs 50 --workers 8 --lr 5e-5 \
  --frames-per-video 8 --frames-strategy fixed
```

### DINO – fps sampling (set steps per epoch)
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method dino \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/dino_vitl14_336 \
  --epochs 50 --workers 8 --lr 5e-5 \
  --iters-per-epoch 1000
```

### DINO – fixed frames per video
```bash
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method dino \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/dino_vitl14_336 \
  --epochs 50 --workers 8 --lr 5e-5 \
  --frames-per-video 16 --frames-strategy min \
  --iters-per-epoch 1000
```

### Notes
- SimCLR S3 loader uses drop_last=True for full contrastive batches.
- With fixed frames per video, total steps per full epoch ≈ dataset_len / batch_size.
- Logs: `<output_dir>/logs/`; metrics: `<output_dir>/logs/metrics.csv`; checkpoints: `<output_dir>/checkpoints/`.

## Run persistently on AWS

### Option A: tmux (recommended)
```bash
tmux new -s ssl
bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method simclr \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/simclr_vitl14_336 \
  --epochs 50 --workers 8 --lr 1e-4 \
  --frames-per-video 16 --frames-strategy min --frames-selection random \
  --delete-after-use
# detach: Ctrl-b then d
# reattach later: tmux attach -t ssl
```

### Option B: nohup
Internal logs are already written by the launcher to `<output_dir>/logs/train_<method>_<timestamp>.log`.
You can silence terminal echo and rely on those logs by redirecting to /dev/null:
```bash
nohup bash /home/ec2-user/ssl_training/scripts/run_ssl_training.sh \
  --method simclr \
  --bucket BUCKET --videos-prefix VIDEOS_PREFIX \
  --grounding-prefix GROUNDING_PREFIX \
  --output OUTPUT_DIR/simclr_vitl14_336 \
  --epochs 50 --workers 8 --lr 1e-4 \
  --frames-per-video 16 --frames-strategy min --frames-selection random \
  --delete-after-use \
  >/dev/null 2>&1 &
disown
```

### Where outputs/logs are saved
- Combined stdout+stderr from the training process is tee'd into: `<output_dir>/logs/train_<method>_<timestamp>.log`.
- Metrics CSV: `<output_dir>/logs/metrics.csv`.
- Checkpoints: `<output_dir>/checkpoints/`.
- If you run nohup without redirect, you may also see a `nohup.out` in your working directory (safe to ignore).

### How to check if it is still running
```bash
# Show matching processes
pgrep -fl run_ssl_training.sh
pgrep -fl train_simclr.py   # or train_mae.py / train_dino.py

# Tail the current training log
tail -f OUTPUT_DIR/simclr_vitl14_336/logs/train_simclr_*.log

# Or view metrics as they update
tail -f OUTPUT_DIR/simclr_vitl14_336/logs/metrics.csv
```


