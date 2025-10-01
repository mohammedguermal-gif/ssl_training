import os
import math
import argparse
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from open_clip import create_model_and_transforms
from datasets.s3_ssl_iterable import make_s3_dino_loader


def is_image_file(path: str) -> bool:
    lower = path.lower()
    return lower.endswith((".jpg", ".jpeg", ".png", ".bmp"))


class ImageFolderTemporalMultiCrop(Dataset):
    def __init__(
        self,
        root_dir: str,
        global_crop_size: int,
        local_crop_size: int,
        num_local_crops: int,
        temporal_window: int = 0,
        temporal_neighbors: int = 0,
        temporal_local_crops: int = 0,
    ):
        self.root_dir = root_dir
        # Build mapping: dir -> sorted image files
        self.dir_to_files: Dict[str, List[str]] = {}
        for r, _, files in os.walk(root_dir):
            image_files = [os.path.join(r, f) for f in files if is_image_file(f)]
            if image_files:
                image_files.sort()
                self.dir_to_files[r] = image_files
        # Flat index of (dir, idx)
        self.index: List[Tuple[str, int]] = []
        for d, files in self.dir_to_files.items():
            for i in range(len(files)):
                self.index.append((d, i))
        if len(self.index) == 0:
            raise RuntimeError(f"No images found under {root_dir}")

        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)

        # Transforms
        self.global_transform1 = T.Compose(
            [
                T.RandomResizedCrop(global_crop_size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(0.4, 0.4, 0.2, 0.1),
                T.RandomGrayscale(p=0.2),
                T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
        self.global_transform2 = T.Compose(
            [
                T.RandomResizedCrop(global_crop_size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(0.4, 0.4, 0.2, 0.1),
                T.RandomGrayscale(p=0.2),
                T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
                T.RandomSolarize(0.5, p=0.2),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
        self.num_local_crops = num_local_crops
        self.local_transform = T.Compose(
            [
                T.RandomResizedCrop(local_crop_size, scale=(0.05, 0.4), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(0.4, 0.4, 0.2, 0.1),
                T.RandomGrayscale(p=0.2),
                T.GaussianBlur(kernel_size=17, sigma=(0.1, 2.0)),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )

        # Temporal params
        self.temporal_window = max(0, int(temporal_window))
        self.temporal_neighbors = max(0, int(temporal_neighbors))
        self.temporal_local_crops = max(0, int(temporal_local_crops))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, flat_idx: int):
        dir_path, i = self.index[flat_idx]
        files = self.dir_to_files[dir_path]
        anchor_path = files[i]
        img = Image.open(anchor_path).convert("RGB")

        crops: List[torch.Tensor] = []
        # Anchor crops: 2 global + N local
        crops.append(self.global_transform1(img))
        crops.append(self.global_transform2(img))
        for _ in range(self.num_local_crops):
            crops.append(self.local_transform(img))

        # Temporal neighbors as additional student local crops
        if self.temporal_window > 0 and self.temporal_neighbors > 0 and self.temporal_local_crops > 0:
            left = max(0, i - self.temporal_window)
            right = min(len(files) - 1, i + self.temporal_window)
            candidate_indices = [j for j in range(left, right + 1) if j != i]
            if len(candidate_indices) > 0:
                # Sample without replacement if possible
                if self.temporal_neighbors <= len(candidate_indices):
                    chosen = torch.randperm(len(candidate_indices))[: self.temporal_neighbors].tolist()
                    neighbors = [candidate_indices[c] for c in chosen]
                else:
                    # With replacement if not enough candidates
                    neighbors = [candidate_indices[k % len(candidate_indices)] for k in range(self.temporal_neighbors)]
                for n_idx in neighbors:
                    n_img = Image.open(files[n_idx]).convert("RGB")
                    for _ in range(self.temporal_local_crops):
                        crops.append(self.local_transform(n_img))

        return crops


def collate_multi_crops(batch):
    num_views = len(batch[0])
    return [torch.stack([sample[i] for sample in batch], dim=0) for i in range(num_views)]


class DINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 8192, hidden_dim: int = 4096, bottleneck_dim: int = 256, normalize_last_layer: bool = True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
        )
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        if normalize_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1)
        x = self.last_layer(x)
        return x


@dataclass
class Args:
    frames_dir: str
    output_dir: str
    model: str = "ViT-L-14-336"
    pretrained: str = "openai"
    global_size: int = 336
    local_size: int = 96
    local_crops: int = 6
    temporal_window: int = 0
    temporal_neighbors: int = 0
    temporal_local_crops: int = 0
    batch_size: int = 64
    epochs: int = 50
    lr: float = 5e-5
    weight_decay: float = 0.04
    workers: int = 8
    accumulate_steps: int = 1
    log_interval: int = 50
    seed: int = 42
    resume: Optional[str] = None
    out_dim: int = 8192
    teacher_temp: float = 0.07
    warmup_teacher_temp: float = 0.04
    warmup_teacher_epochs: int = 10
    student_temp: float = 0.1
    momentum_teacher: float = 0.996
    # Optional S3 streaming
    s3_bucket: Optional[str] = None
    s3_videos_prefix: Optional[str] = None
    s3_cache_dir: str = "/tmp/s3_video_cache"
    s3_fps: int = 2
    s3_crop_mode: str = "clip_center"
    s3_size: int = 336
    grounding_results_prefix: Optional[str] = None
    # For iterable loaders without known length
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
    p.add_argument("--global_size", type=int, default=336)
    p.add_argument("--local_size", type=int, default=96)
    p.add_argument("--local_crops", type=int, default=6)
    p.add_argument("--temporal_window", type=int, default=0, help="Window in frames for temporal neighbors (0 disables)")
    p.add_argument("--temporal_neighbors", type=int, default=0, help="Number of neighbor frames to sample as positives")
    p.add_argument("--temporal_local_crops", type=int, default=0, help="Local crops per temporal neighbor for student views")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.04)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--accumulate_steps", type=int, default=1)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--out_dim", type=int, default=8192)
    p.add_argument("--teacher_temp", type=float, default=0.07)
    p.add_argument("--warmup_teacher_temp", type=float, default=0.04)
    p.add_argument("--warmup_teacher_epochs", type=int, default=10)
    p.add_argument("--student_temp", type=float, default=0.1)
    p.add_argument("--momentum_teacher", type=float, default=0.996)
    # S3 streaming options
    p.add_argument("--s3_bucket", type=str, default=None)
    p.add_argument("--s3_videos_prefix", type=str, default=None)
    p.add_argument("--s3_cache_dir", type=str, default="/tmp/s3_video_cache")
    p.add_argument("--s3_fps", type=int, default=2)
    p.add_argument("--s3_crop_mode", type=str, default="clip_center")
    p.add_argument("--s3_size", type=int, default=336)
    p.add_argument("--grounding_results_prefix", type=str, default=None)
    p.add_argument("--iters_per_epoch", type=int, default=0, help="Steps per epoch when using iterable S3 loader (0=auto from len)")
    p.add_argument("--frames_per_video", type=int, default=None, help="If set, sample K frames per video (overrides fps mode)")
    p.add_argument("--frames_strategy", type=str, default="min", choices=["min", "fixed"], help="'min': up to K; 'fixed': repeat last to reach K")
    p.add_argument("--frames_selection", type=str, default="uniform", choices=["uniform", "random"], help="How to pick K frames when video is longer than K")
    p.add_argument("--delete_after_use", action="store_true", help="Delete cached video after processing it")
    args = p.parse_args()
    return Args(**vars(args))


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_teacher(student: nn.Module, teacher: nn.Module, m: float):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(m).add_(ps.data, alpha=1 - m)


def cosine_sched(base_value: float, final_value: float, epochs: int, niter_per_ep: int, warmup_epochs: int = 0, start_warmup_value: Optional[float] = None):
    if start_warmup_value is None:
        start_warmup_value = base_value
    warmup_iters = warmup_epochs * niter_per_ep
    total_iters = epochs * niter_per_ep
    schedule = []
    for i in range(total_iters):
        if i < warmup_iters:
            schedule.append(start_warmup_value + (base_value - start_warmup_value) * i / max(1, warmup_iters))
        else:
            t = (i - warmup_iters) / max(1, (total_iters - warmup_iters))
            schedule.append(final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * t)))
    return schedule


def dino_loss_function(student_outputs: List[torch.Tensor], teacher_outputs: List[torch.Tensor], student_temp: float, teacher_temp: float, center: torch.Tensor) -> torch.Tensor:
    # student_outputs: list of [B, K] for all views (global + local)
    # teacher_outputs: list of [B, K] for global views only
    num_global = len(teacher_outputs)
    total_loss = 0.0
    n_loss_terms = 0
    teacher_probs = [torch.softmax((t - center) / teacher_temp, dim=-1).detach() for t in teacher_outputs]
    student_log_probs = [torch.log_softmax(s / student_temp, dim=-1) for s in student_outputs]
    for t_idx in range(num_global):
        for s_idx in range(len(student_outputs)):
            if s_idx == t_idx:
                continue
            loss = torch.sum(-teacher_probs[t_idx] * student_log_probs[s_idx], dim=-1).mean()
            total_loss += loss
            n_loss_terms += 1
    return total_loss / n_loss_terms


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
    student_model, _, _ = create_model_and_transforms(
        model_name=args.model,
        pretrained=args.pretrained,
        precision="fp32",
        device=device,
    )
    teacher_model, _, _ = create_model_and_transforms(
        model_name=args.model,
        pretrained=args.pretrained,
        precision="fp32",
        device=device,
    )

    for p in student_model.parameters():
        p.requires_grad_(False)
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    student_visual: nn.Module = student_model.visual
    teacher_visual: nn.Module = teacher_model.visual
    for p in student_visual.parameters():
        p.requires_grad_(True)
    # teacher stays no-grad; updated via EMA

    feat_dim = student_visual.output_dim
    student_head = DINOHead(in_dim=feat_dim, out_dim=args.out_dim).to(device)
    teacher_head = DINOHead(in_dim=feat_dim, out_dim=args.out_dim).to(device)
    teacher_head.load_state_dict(student_head.state_dict())
    for p in teacher_head.parameters():
        p.requires_grad_(False)

    if args.s3_bucket and args.s3_videos_prefix:
        loader = make_s3_dino_loader(
            bucket=args.s3_bucket,
            prefix=args.s3_videos_prefix,
            cache_dir=args.s3_cache_dir,
            batch_size=args.batch_size,
            num_workers=args.workers,
            fps=args.s3_fps,
            crop_mode=args.s3_crop_mode,
            size=args.s3_size,
            global_size=args.global_size,
            local_size=args.local_size,
            local_crops=args.local_crops,
            grounding_results_prefix=args.grounding_results_prefix,
            frames_per_video=args.frames_per_video,
            frames_strategy=args.frames_strategy,
            frames_selection=args.frames_selection,
            delete_after_use=args.delete_after_use,
        )
    else:
        dataset = ImageFolderTemporalMultiCrop(
            root_dir=args.frames_dir,
            global_crop_size=args.global_size,
            local_crop_size=args.local_size,
            num_local_crops=args.local_crops,
            temporal_window=args.temporal_window,
            temporal_neighbors=args.temporal_neighbors,
            temporal_local_crops=args.temporal_local_crops,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_multi_crops,
        )

    params = list(filter(lambda p: p.requires_grad, student_visual.parameters())) + list(student_head.parameters())
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    # Use mixed precision autocast on CUDA with FP32 weights
    use_fp16 = (device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    # Determine steps per epoch for schedules
    # Determine steps per epoch for schedules and progress
    if args.iters_per_epoch > 0:
        niter_per_ep = args.iters_per_epoch
    else:
        try:
            niter_per_ep = len(loader)
        except TypeError:
            # Try dataset length (fixed-frames mode)
            try:
                ds_len = len(loader.dataset)  # type: ignore[attr-defined]
                niter_per_ep = max(ds_len // args.batch_size, 1)
            except Exception:
                niter_per_ep = 1000
    momentum_schedule = cosine_sched(args.momentum_teacher, 1.0, args.epochs, niter_per_ep)
    teacher_temp_schedule = cosine_sched(args.teacher_temp, args.teacher_temp, args.epochs, niter_per_ep, warmup_epochs=args.warmup_teacher_epochs, start_warmup_value=args.warmup_teacher_temp)

    center = torch.zeros(1, args.out_dim, device=device)
    center_momentum = 0.9

    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        state = torch.load(args.resume, map_location=device)
        student_visual.load_state_dict(state["visual"])  # type: ignore
        student_head.load_state_dict(state["student_head"])  # type: ignore
        teacher_visual.load_state_dict(state["teacher_visual"])  # type: ignore
        teacher_head.load_state_dict(state["teacher_head"])  # type: ignore
        optimizer.load_state_dict(state["optimizer"])  # type: ignore
        center = state.get("center", center)
        start_epoch = state.get("epoch", 0)

    global_crops = 2
    total_steps = args.epochs * len(loader)
    step_idx = start_epoch * len(loader)

    import csv
    metrics_path = os.path.join(logs_dir, "metrics.csv")
    metrics_fh = open(metrics_path, "a", newline="")
    metrics_writer = csv.writer(metrics_fh)
    if start_epoch == 0 and (os.path.getsize(metrics_path) if os.path.exists(metrics_path) else 0) == 0:
        metrics_writer.writerow(["epoch", "avg_loss", "teacher_temp_last", "momentum_last"])  # header

    for epoch in range(start_epoch, args.epochs):
        student_visual.train()
        student_head.train()
        teacher_visual.eval()
        teacher_head.eval()
        running_loss = 0.0
        # Progress bar compatible with iterable loaders
        total_steps = niter_per_ep
        with tqdm(total=total_steps, desc=f"Epoch {epoch+1}/{args.epochs}") as pbar:
            for it, views in enumerate(loader):
                # views: list of tensors [B, C, H, W]
                views = [v.to(device, non_blocking=True) for v in views]
                if use_fp16:
                    with torch.cuda.amp.autocast(enabled=True):
                        student_out: List[torch.Tensor] = []
                        for v in views:
                            feat = student_visual(v)
                            out = student_head(feat)
                            student_out.append(out)

                        with torch.no_grad():
                            teacher_out: List[torch.Tensor] = []
                            for i in range(global_crops):
                                feat_t = teacher_visual(views[i])
                                out_t = teacher_head(feat_t)
                                teacher_out.append(out_t)

                            temp = teacher_temp_schedule[step_idx]

                        loss = dino_loss_function(student_out, teacher_out, args.student_temp, temp, center) / args.accumulate_steps

                    scaler.scale(loss).backward()
                    if (it + 1) % args.accumulate_steps == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    student_out: List[torch.Tensor] = []
                    for v in views:
                        feat = student_visual(v)
                        out = student_head(feat)
                        student_out.append(out)

                    with torch.no_grad():
                        teacher_out: List[torch.Tensor] = []
                        for i in range(global_crops):
                            feat_t = teacher_visual(views[i])
                            out_t = teacher_head(feat_t)
                            teacher_out.append(out_t)

                        temp = teacher_temp_schedule[step_idx]

                    loss = dino_loss_function(student_out, teacher_out, args.student_temp, temp, center) / args.accumulate_steps
                    loss.backward()
                    if (it + 1) % args.accumulate_steps == 0:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                    # EMA update teacher
                    m = momentum_schedule[step_idx]
                    update_teacher(student_visual, teacher_visual, m)
                    update_teacher(student_head, teacher_head, m)

                # Update center
                with torch.no_grad():
                    batch_center = torch.cat(teacher_out).mean(dim=0, keepdim=True)
                    center = center * center_momentum + batch_center * (1 - center_momentum)

                running_loss += loss.item() * args.accumulate_steps
                if (it + 1) % args.log_interval == 0:
                    m_log = momentum_schedule[min(step_idx, len(momentum_schedule) - 1)]
                    pbar.set_postfix({"loss": f"{running_loss / (it+1):.4f}", "temp": f"{temp:.3f}", "m": f"{m_log:.5f}"})
                pbar.update(1)
                step_idx += 1
                # If using iterable loader with target steps per epoch, break early
                if total_steps is not None and (it + 1) >= total_steps:
                    break

        ckpt = {
            "epoch": epoch + 1,
            "visual": student_visual.state_dict(),
            "student_head": student_head.state_dict(),
            "teacher_visual": teacher_visual.state_dict(),
            "teacher_head": teacher_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "center": center,
            "args": vars(args),
        }
        torch.save(ckpt, os.path.join(ckpt_dir, "last.pt"))
        if (epoch + 1) % 5 == 0:
            torch.save(ckpt, os.path.join(ckpt_dir, f"epoch_{epoch+1}.pt"))

        # Write metrics (use last step's temp and momentum for the epoch)
        avg_loss = running_loss / max(len(loader), 1)
        last_temp = teacher_temp_schedule[min(step_idx - 1, len(teacher_temp_schedule) - 1)] if step_idx > 0 else args.teacher_temp
        last_m = momentum_schedule[min(step_idx - 1, len(momentum_schedule) - 1)] if step_idx > 0 else args.momentum_teacher
        metrics_writer.writerow([epoch + 1, f"{avg_loss:.6f}", f"{last_temp:.6f}", f"{last_m:.6f}"])
        metrics_fh.flush()

    metrics_fh.close()
    print("Training complete. Checkpoints saved under:", ckpt_dir)


if __name__ == "__main__":
    main()


