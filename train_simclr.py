import os
import math
import argparse
from dataclasses import dataclass
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm

import open_clip
from open_clip import create_model_and_transforms
from datasets.s3_ssl_iterable import make_s3_simclr_loader


def is_image_file(path: str) -> bool:
    lower = path.lower()
    return lower.endswith((".jpg", ".jpeg", ".png", ".bmp"))


class ImageFolderFlat(Dataset):
    def __init__(self, root_dir: str, transform: Optional[T.Compose] = None):
        self.root_dir = root_dir
        self.transform = transform
        self.items = []
        for r, _, files in os.walk(root_dir):
            for f in files:
                if is_image_file(f):
                    self.items.append(os.path.join(r, f))
        if len(self.items) == 0:
            raise RuntimeError(f"No images found under {root_dir}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        path = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is None:
            return img, img
        return self.transform(img)


class TwoCropsTransform:
    def __init__(self, base_transform: T.Compose):
        self.base_transform = base_transform

    def __call__(self, x: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.base_transform(x)
        k = self.base_transform(x)
        return q, k


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        # Normalize and build 2N representations
        z_i = nn.functional.normalize(z_i, dim=1)
        z_j = nn.functional.normalize(z_j, dim=1)
        reps = torch.cat([z_i, z_j], dim=0)  # [2N, D]

        # Cosine similarity logits
        sim = torch.matmul(reps, reps.T) / self.temperature  # [2N, 2N]

        # Mask self-similarity
        batch_size = z_i.shape[0]
        diag = torch.eye(2 * batch_size, device=reps.device, dtype=torch.bool)
        sim = sim.masked_fill(diag, float('-inf'))

        # For samples 0..N-1, positives are N..2N-1; for N..2N-1, positives are 0..N-1
        pos_indices = torch.arange(2 * batch_size, device=reps.device)
        pos_indices = (pos_indices + batch_size) % (2 * batch_size)

        log_prob = nn.functional.log_softmax(sim, dim=1)
        loss = -log_prob[torch.arange(2 * batch_size, device=reps.device), pos_indices].mean()
        return loss


def build_simclr_transforms(image_size: int) -> T.Compose:
    return TwoCropsTransform(
        T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.2, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
                T.ToTensor(),
                T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
            ]
        )
    )


@dataclass
class Args:
    frames_dir: str
    output_dir: str
    model: str = "ViT-L-14-336"
    pretrained: str = "openai"
    image_size: int = 336
    batch_size: int = 256
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 0.05
    workers: int = 8
    accumulate_steps: int = 1
    log_interval: int = 50
    seed: int = 42
    resume: Optional[str] = None
    # Optional S3 streaming (overrides local frames_dir when provided)
    s3_bucket: Optional[str] = None
    s3_videos_prefix: Optional[str] = None
    s3_cache_dir: str = "/tmp/s3_video_cache"
    s3_fps: int = 2
    s3_crop_mode: str = "clip_center"
    s3_size: int = 336
    grounding_results_prefix: Optional[str] = None
    iters_per_epoch: int = 0
    frames_per_video: Optional[int] = None
    frames_strategy: str = "min"
    frames_selection: str = "uniform"
    delete_after_use: bool = False


def parse_args() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--frames_dir", type=str, required=False, default=None)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--model", type=str, default="ViT-L-14-336")
    p.add_argument("--pretrained", type=str, default="openai")
    p.add_argument("--image_size", type=int, default=336)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--accumulate_steps", type=int, default=1)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    # S3 streaming options
    p.add_argument("--s3_bucket", type=str, default=None)
    p.add_argument("--s3_videos_prefix", type=str, default=None)
    p.add_argument("--s3_cache_dir", type=str, default="/tmp/s3_video_cache")
    p.add_argument("--s3_fps", type=int, default=2)
    p.add_argument("--s3_crop_mode", type=str, default="clip_center")
    p.add_argument("--s3_size", type=int, default=336)
    p.add_argument("--grounding_results_prefix", type=str, default=None, help="S3 prefix with *_results.json to filter videos")
    p.add_argument("--iters_per_epoch", type=int, default=0, help="Steps per epoch when using iterable loader (0=auto)")
    p.add_argument("--frames_per_video", type=int, default=None, help="If set, sample K frames per video (overrides fps mode)")
    p.add_argument("--frames_strategy", type=str, default="min", choices=["min", "fixed"], help="'min': up to K; 'fixed': repeat last to reach K")
    p.add_argument("--frames_selection", type=str, default="uniform", choices=["uniform", "random"], help="How to pick K frames when video is longer than K")
    p.add_argument("--delete_after_use", action="store_true", help="Delete cached video after processing it")
    args = p.parse_args()
    return Args(**vars(args))


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cudnn.benchmark = True

    print(f"Loading OpenCLIP model {args.model} pretrained={args.pretrained}")
    model, _, _ = create_model_and_transforms(
        model_name=args.model,
        pretrained=args.pretrained,
        precision="fp32",
        device=device,
    )

    visual: nn.Module = model.visual
    for p in model.parameters():
        p.requires_grad_(False)
    for p in visual.parameters():
        p.requires_grad_(True)

    projection_dim = 256
    projector = nn.Sequential(
        nn.Linear(visual.output_dim, 4096),
        nn.ReLU(inplace=True),
        nn.Linear(4096, projection_dim),
    ).to(device)

    for m in projector.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Build dataloader: prefer S3 streaming if bucket/prefix provided
    if args.s3_bucket and args.s3_videos_prefix:
        loader = make_s3_simclr_loader(
            bucket=args.s3_bucket,
            prefix=args.s3_videos_prefix,
            cache_dir=args.s3_cache_dir,
            batch_size=args.batch_size,
            num_workers=args.workers,
            fps=args.s3_fps,
            crop_mode=args.s3_crop_mode,
            size=args.s3_size,
            image_size=args.image_size,
            grounding_results_prefix=args.grounding_results_prefix,
            videos_per_cycle=4,
            frames_per_video=args.frames_per_video,
            frames_strategy=args.frames_strategy,
            frames_selection=args.frames_selection,
            delete_after_use=args.delete_after_use,
        )
    else:
        if args.frames_dir is None:
            raise ValueError("Either --frames_dir (local) or --s3_bucket and --s3_videos_prefix (S3) must be provided")
        transform = build_simclr_transforms(args.image_size)
        dataset = ImageFolderFlat(args.frames_dir, transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)

    optimizer = optim.AdamW(
        list(filter(lambda p: p.requires_grad, visual.parameters())) + list(projector.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    # Use mixed precision autocast on CUDA with FP32 weights (recommended)
    use_fp16 = (device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    criterion = NTXentLoss(temperature=0.2)

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        state = torch.load(args.resume, map_location=device)
        visual.load_state_dict(state["visual"])  # type: ignore
        projector.load_state_dict(state["projector"])  # type: ignore
        optimizer.load_state_dict(state["optimizer"])  # type: ignore
        start_epoch = state.get("epoch", 0)

    import csv
    metrics_path = os.path.join(logs_dir, "metrics.csv")
    metrics_fh = open(metrics_path, "a", newline="")
    metrics_writer = csv.writer(metrics_fh)
    if start_epoch == 0 and (os.path.getsize(metrics_path) if os.path.exists(metrics_path) else 0) == 0:
        metrics_writer.writerow(["epoch", "avg_loss"])  # header

    for epoch in range(start_epoch, args.epochs):
        visual.train()
        projector.train()
        epoch_loss = 0.0
        # Handle iterable DataLoader without __len__
        # Determine total steps for progress
        total_steps = args.iters_per_epoch if args.iters_per_epoch > 0 else None
        if total_steps is None:
            # If dataset provides a sample count (fixed frames mode), convert to batch count
            try:
                ds_len = len(loader.dataset)  # type: ignore[attr-defined]
                total_steps = max(ds_len // args.batch_size, 1)
            except Exception:
                total_steps = None
        step_count = 0
        with tqdm(total=total_steps, desc=f"Epoch {epoch+1}/{args.epochs}") as pbar:
            for step, (q, k) in enumerate(loader):
                q = q.to(device, non_blocking=True)
                k = k.to(device, non_blocking=True)

                if use_fp16:
                    with torch.cuda.amp.autocast(enabled=True):
                        q_feat = visual(q)
                        k_feat = visual(k)
                        z_i = projector(q_feat)
                        z_j = projector(k_feat)
                        loss = criterion(z_i, z_j) / args.accumulate_steps
                    scaler.scale(loss).backward()
                    if (step + 1) % args.accumulate_steps == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    q_feat = visual(q)
                    k_feat = visual(k)
                    z_i = projector(q_feat)
                    z_j = projector(k_feat)
                    loss = criterion(z_i, z_j) / args.accumulate_steps
                    loss.backward()
                    if (step + 1) % args.accumulate_steps == 0:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                epoch_loss += loss.item() * args.accumulate_steps
                step_count += 1
                if (step + 1) % args.log_interval == 0:
                    denom = max(step_count, 1)
                    pbar.set_postfix({"loss": f"{epoch_loss / denom:.4f}"})
                pbar.update(1)
                # Early stop if fixed iters_per_epoch requested
                if args.iters_per_epoch > 0 and step_count >= args.iters_per_epoch:
                    break

        ckpt = {
            "epoch": epoch + 1,
            "visual": visual.state_dict(),
            "projector": projector.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(ckpt, os.path.join(ckpt_dir, "last.pt"))
        if (epoch + 1) % 5 == 0:
            torch.save(ckpt, os.path.join(ckpt_dir, f"epoch_{epoch+1}.pt"))

        # Write metrics
        avg_loss = epoch_loss / max(step_count, 1)
        metrics_writer.writerow([epoch + 1, f"{avg_loss:.6f}"])
        metrics_fh.flush()

    metrics_fh.close()
    print("Training complete. Checkpoints saved under:", ckpt_dir)


if __name__ == "__main__":
    main()



