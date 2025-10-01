import os
import argparse
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from open_clip import create_model_and_transforms


@dataclass
class Args:
    train_dir: str
    val_dir: str
    num_classes: int
    model: str = "ViT-L-14-336"
    pretrained: str = "laion2b_s32b_b82k"
    ssl_ckpt: Optional[str] = None
    batch_size: int = 128
    epochs: int = 10
    lr: float = 1e-3
    workers: int = 8


def parse_args() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", type=str, required=True)
    p.add_argument("--val_dir", type=str, required=True)
    p.add_argument("--num_classes", type=int, required=True)
    p.add_argument("--model", type=str, default="ViT-L-14-336")
    p.add_argument("--pretrained", type=str, default="laion2b_s32b_b82k")
    p.add_argument("--ssl_ckpt", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    return Args(**vars(args))


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _, transform = create_model_and_transforms(
        model_name=args.model, pretrained=args.pretrained, precision="fp16" if device == "cuda" else "fp32", device=device
    )
    visual: nn.Module = model.visual
    for p in model.parameters():
        p.requires_grad_(False)
    for p in visual.parameters():
        p.requires_grad_(False)

    # Optionally load SSL checkpoint into visual tower
    if args.ssl_ckpt and os.path.isfile(args.ssl_ckpt):
        state = torch.load(args.ssl_ckpt, map_location=device)
        if "visual" in state:
            visual.load_state_dict(state["visual"])  # type: ignore

    feat_dim = visual.output_dim
    linear = nn.Linear(feat_dim, args.num_classes).to(device)

    train_tf = T.Compose([
        T.Resize((336, 336), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    val_tf = train_tf

    train_ds = ImageFolder(args.train_dir, transform=train_tf)
    val_ds = ImageFolder(args.val_dir, transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    opt = optim.AdamW(linear.parameters(), lr=args.lr)
    best_acc = 0.0
    best_path = os.path.join("outputs", "eval_linear")
    os.makedirs(best_path, exist_ok=True)
    best_file = os.path.join(best_path, "best_linear.pt")

    for epoch in range(args.epochs):
        linear.train()
        with tqdm(total=len(train_loader), desc=f"Train epoch {epoch+1}/{args.epochs}") as pbar:
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                    feats = visual(images)
                    logits = linear(feats)
                    loss = nn.functional.cross_entropy(logits, labels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                pbar.update(1)

        # Eval
        linear.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                feats = visual(images)
                logits = linear(feats)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.numel()
        acc = correct / max(total, 1)
        if acc > best_acc:
            best_acc = acc
            torch.save({"linear": linear.state_dict(), "acc": best_acc}, best_file)
        print(f"Val acc: {acc:.4f} (best {best_acc:.4f})")


if __name__ == "__main__":
    main()


