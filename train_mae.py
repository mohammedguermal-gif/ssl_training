import os
import math
import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from einops import rearrange

from open_clip import create_model_and_transforms
from datasets.s3_ssl_iterable import make_s3_mae_loader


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
        if self.transform is not None:
            img = self.transform(img)
        return img


class SimMIMHead(nn.Module):
    def __init__(self, embed_dim: int, patch_size: int):
        super().__init__()
        self.proj = nn.Linear(embed_dim, 3 * patch_size * patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


@dataclass
class Args:
    frames_dir: str
    output_dir: str
    model: str = "ViT-L-14-336"
    pretrained: str = "openai"
    image_size: int = 336
    mask_ratio: float = 0.6
    batch_size: int = 128
    epochs: int = 50
    lr: float = 5e-5
    weight_decay: float = 0.05
    workers: int = 8
    accumulate_steps: int = 1
    log_interval: int = 50
    seed: int = 42
    resume: Optional[str] = None
    # Optional S3 streaming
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
    iters_per_epoch: int = 0


def parse_args() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--frames_dir", type=str, required=False, default=None)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--model", type=str, default="ViT-L-14-336")
    p.add_argument("--pretrained", type=str, default="openai")
    p.add_argument("--image_size", type=int, default=336)
    p.add_argument("--mask_ratio", type=float, default=0.6)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-5)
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
    p.add_argument("--grounding_results_prefix", type=str, default=None)
    p.add_argument("--iters_per_epoch", type=int, default=0, help="Steps per epoch when using iterable loader (0=auto)")
    p.add_argument("--frames_per_video", type=int, default=None, help="If set, sample K frames per video (overrides fps mode)")
    p.add_argument("--frames_strategy", type=str, default="min", choices=["min", "fixed"], help="'min': up to K; 'fixed': repeat last to reach K")
    p.add_argument("--frames_selection", type=str, default="uniform", choices=["uniform", "random"], help="How to pick K frames when video is longer than K")
    p.add_argument("--delete_after_use", action="store_true", help="Delete cached video after processing it")
    p.add_argument("--iters_per_epoch", type=int, default=0, help="Steps per epoch when using iterable loader (0=auto)")
    args = p.parse_args()
    return Args(**vars(args))


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_patch_size(visual: nn.Module) -> int:
    if hasattr(visual, "patch_size"):
        ps = getattr(visual, "patch_size")
        if isinstance(ps, tuple):
            return ps[0]
        return int(ps)
    if hasattr(visual, "conv1") and hasattr(visual.conv1, "kernel_size"):
        return int(visual.conv1.kernel_size[0])
    raise AttributeError("Cannot infer patch size from visual tower")


def encode_patches_with_mask(
    visual: nn.Module,
    images: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, int, int]:
    B, C, H, W = images.shape
    assert hasattr(visual, "conv1"), "Expected CLIP-style ViT with conv1"
    x = visual.conv1(images)  # (B, D, H', W') where H'=W'=H/patch
    D = x.shape[1]
    h, w = x.shape[2], x.shape[3]

    x = x.reshape(B, D, h * w).permute(0, 2, 1)  # (B, N, D)
    cls = visual.class_embedding.to(x.dtype) + torch.zeros(B, 1, D, dtype=x.dtype, device=x.device)

    pos = visual.positional_embedding.to(x.dtype)
    if pos.shape[1] != (1 + h * w):
        # Interpolate positional embeddings if size differs
        cls_pos = pos[:, :1]
        patch_pos = pos[:, 1:]
        patch_pos = patch_pos.reshape(1, int(math.sqrt(patch_pos.shape[1])), int(math.sqrt(patch_pos.shape[1])), -1)
        patch_pos = patch_pos.permute(0, 3, 1, 2)
        patch_pos = torch.nn.functional.interpolate(patch_pos, size=(h, w), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h * w, -1)
        pos = torch.cat([cls_pos, patch_pos], dim=1)

    # Apply mask by replacing selected patch tokens with learned mask token
    if not hasattr(visual, "mask_token"):
        visual.mask_token = nn.Parameter(torch.zeros(1, 1, D, device=x.device, dtype=x.dtype))  # type: ignore
        nn.init.trunc_normal_(visual.mask_token, std=0.02)  # type: ignore

    x = x + pos[:, 1:, :]
    mask_token = visual.mask_token.expand(B, x.shape[1], -1)  # type: ignore
    x = torch.where(mask.unsqueeze(-1), mask_token, x)

    x = torch.cat([cls + pos[:, :1, :], x], dim=1)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)
    x = visual.transformer(x)
    x = x.permute(1, 0, 2)
    x = visual.ln_post(x)
    return x[:, 1:, :], h, w


def patchify_pixels(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    B, C, H, W = x.shape
    assert H % patch_size == 0 and W % patch_size == 0
    h = H // patch_size
    w = W // patch_size
    patches = rearrange(x, "b c (h p1) (w p2) -> b (h w) (c p1 p2)", p1=patch_size, p2=patch_size)
    return patches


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

    patch_size = get_patch_size(visual)
    embed_dim = visual.transformer.width if hasattr(visual.transformer, "width") else visual.ln_pre.weight.shape[0]
    head = SimMIMHead(embed_dim=embed_dim, patch_size=patch_size).to(device)

    if args.s3_bucket and args.s3_videos_prefix:
        loader = make_s3_mae_loader(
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
            frames_per_video=args.frames_per_video,
            frames_strategy=args.frames_strategy,
            frames_selection=args.frames_selection,
            delete_after_use=args.delete_after_use,
        )
    else:
        transform = T.Compose(
            [
                T.RandomResizedCrop(args.image_size, scale=(0.6, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
            ]
        )
        dataset = ImageFolderFlat(args.frames_dir, transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)

    optimizer = optim.AdamW(
        list(filter(lambda p: p.requires_grad, visual.parameters())) + list(head.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    # Use mixed precision autocast on CUDA with FP32 weights
    use_fp16 = (device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        state = torch.load(args.resume, map_location=device)
        visual.load_state_dict(state["visual"])  # type: ignore
        head.load_state_dict(state["head"])  # type: ignore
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
        head.train()
        running_loss = 0.0
        total_steps = args.iters_per_epoch if args.iters_per_epoch > 0 else None
        if total_steps is None:
        total_steps = args.iters_per_epoch if args.iters_per_epoch > 0 else None
        if total_steps is None:
            # Auto total using dataset length in fixed-frames mode
            try:
                ds_len = len(loader.dataset)  # type: ignore[attr-defined]
                total_steps = max(ds_len // args.batch_size, 1)
            except Exception:
                try:
                    total_steps = len(loader)
                except TypeError:
                    total_steps = None
        step_count = 0
        with tqdm(total=total_steps, desc=f"Epoch {epoch+1}/{args.epochs}") as pbar:
            for step, images in enumerate(loader):
                images = images.to(device, non_blocking=True)
                B, _, H, W = images.shape
                # Random mask per sample: True => masked
                grid_h = H // patch_size
                grid_w = W // patch_size
                num_patches = grid_h * grid_w
                num_mask = int(args.mask_ratio * num_patches)
                mask = torch.zeros(B, num_patches, dtype=torch.bool, device=images.device)
                for b in range(B):
                    idx = torch.randperm(num_patches, device=images.device)[:num_mask]
                    mask[b, idx] = True

                if use_fp16:
                    with torch.cuda.amp.autocast(enabled=True):
                        tokens, gh, gw = encode_patches_with_mask(visual, images, mask)
                        pred = head(tokens)
                        target = patchify_pixels(images, patch_size)
                        loss = ((pred[mask] - target[mask]) ** 2).mean() / args.accumulate_steps
                    scaler.scale(loss).backward()
                    if (step + 1) % args.accumulate_steps == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    tokens, gh, gw = encode_patches_with_mask(visual, images, mask)
                    pred = head(tokens)
                    target = patchify_pixels(images, patch_size)
                    loss = ((pred[mask] - target[mask]) ** 2).mean() / args.accumulate_steps
                    loss.backward()
                    if (step + 1) % args.accumulate_steps == 0:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                running_loss += loss.item() * args.accumulate_steps
                step_count += 1
                if (step + 1) % args.log_interval == 0:
                    denom = max(step_count, 1)
                    pbar.set_postfix({"loss": f"{running_loss / denom:.4f}"})
                pbar.update(1)
                if args.iters_per_epoch > 0 and step_count >= args.iters_per_epoch:
                    break

        ckpt = {
            "epoch": epoch + 1,
            "visual": visual.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(ckpt, os.path.join(ckpt_dir, "last.pt"))
        if (epoch + 1) % 5 == 0:
            torch.save(ckpt, os.path.join(ckpt_dir, f"epoch_{epoch+1}.pt"))

        # Write metrics
        avg_loss = running_loss / max(step_count, 1)
        metrics_writer.writerow([epoch + 1, f"{avg_loss:.6f}"])
        metrics_fh.flush()

    metrics_fh.close()
    print("Training complete. Checkpoints saved under:", ckpt_dir)


if __name__ == "__main__":
    main()


