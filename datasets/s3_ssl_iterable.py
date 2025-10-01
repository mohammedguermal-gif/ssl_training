import torchvision.transforms as T
from torch.utils.data import DataLoader
from typing import List, Tuple
import torch

from .s3_video_iterable import S3VideoIterableDataset
import boto3
import os


def build_allowed_sets_from_results(bucket: str, grounding_prefix: str):
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    ids = set()
    bases = set()
    for page in paginator.paginate(Bucket=bucket, Prefix=grounding_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            base = os.path.basename(key)
            if base.endswith("_results.json"):
                vid_mp4 = base[:-len("_results.json")]  # e.g., video_id.mp4
                stem, ext = os.path.splitext(vid_mp4)
                ids.add(stem)
                bases.add(vid_mp4)
    return ids, bases


class TwoCropsTransform:
    def __init__(self, base_transform: T.Compose):
        self.base_transform = base_transform

    def __call__(self, x):
        return self.base_transform(x), self.base_transform(x)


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


def build_mae_transform(image_size: int) -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=(0.6, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
        ]
    )


def build_dino_transforms(global_size: int, local_size: int, local_crops: int) -> Tuple[T.Compose, T.Compose, T.Compose, int]:
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    g1 = T.Compose(
        [
            T.RandomResizedCrop(global_size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(0.4, 0.4, 0.2, 0.1),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
            T.ToTensor(), T.Normalize(mean, std),
        ]
    )
    g2 = T.Compose(
        [
            T.RandomResizedCrop(global_size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(0.4, 0.4, 0.2, 0.1),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
            T.RandomSolarize(0.5, p=0.2),
            T.ToTensor(), T.Normalize(mean, std),
        ]
    )
    l = T.Compose(
        [
            T.RandomResizedCrop(local_size, scale=(0.05, 0.4), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(0.4, 0.4, 0.2, 0.1),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=17, sigma=(0.1, 2.0)),
            T.ToTensor(), T.Normalize(mean, std),
        ]
    )
    return g1, g2, l, local_crops


def make_s3_simclr_loader(
    bucket: str,
    prefix: str,
    cache_dir: str,
    batch_size: int,
    num_workers: int,
    fps: int = 2,
    crop_mode: str = "clip_center",
    size: int = 336,
    image_size: int = 336,
    grounding_results_prefix: str = None,
    videos_per_cycle: int = 1,
    train_json_fps_map: dict = None,
    frames_per_video: int = None,
    frames_strategy: str = "min",
    frames_selection: str = "uniform",
    delete_after_use: bool = False,
):
    allowed_ids = allowed_bases = None
    if grounding_results_prefix is not None:
        allowed_ids, allowed_bases = build_allowed_sets_from_results(bucket, grounding_results_prefix)
    ds = S3VideoIterableDataset(
        bucket=bucket, prefix=prefix, cache_dir=cache_dir, fps=fps, crop_mode=crop_mode, size=size,
        allowed_video_basenames=allowed_bases, allowed_video_ids=allowed_ids,
        transform=build_simclr_transforms(image_size),
        videos_per_cycle=videos_per_cycle,
        fps_map=train_json_fps_map,
        frames_per_video=frames_per_video,
        frames_strategy=frames_strategy,
        frames_selection=frames_selection,
        delete_after_use=delete_after_use,
    )
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers, drop_last=True)


def make_s3_mae_loader(
    bucket: str,
    prefix: str,
    cache_dir: str,
    batch_size: int,
    num_workers: int,
    fps: int = 2,
    crop_mode: str = "clip_center",
    size: int = 336,
    image_size: int = 336,
    grounding_results_prefix: str = None,
    train_json_fps_map: dict = None,
    frames_per_video: int = None,
    frames_strategy: str = "min",
    frames_selection: str = "uniform",
    delete_after_use: bool = False,
):
    allowed_ids = allowed_bases = None
    if grounding_results_prefix is not None:
        allowed_ids, allowed_bases = build_allowed_sets_from_results(bucket, grounding_results_prefix)
    ds = S3VideoIterableDataset(
        bucket=bucket, prefix=prefix, cache_dir=cache_dir, fps=fps, crop_mode=crop_mode, size=size,
        allowed_video_basenames=allowed_bases, allowed_video_ids=allowed_ids,
        transform=build_mae_transform(image_size),
        fps_map=train_json_fps_map,
        frames_per_video=frames_per_video,
        frames_strategy=frames_strategy,
        frames_selection=frames_selection,
        delete_after_use=delete_after_use,
    )
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers, drop_last=True)


def make_s3_dino_loader(
    bucket: str,
    prefix: str,
    cache_dir: str,
    batch_size: int,
    num_workers: int,
    fps: int = 2,
    crop_mode: str = "clip_center",
    size: int = 336,
    global_size: int = 336,
    local_size: int = 96,
    local_crops: int = 6,
    grounding_results_prefix: str = None,
    train_json_fps_map: dict = None,
    frames_per_video: int = None,
    frames_strategy: str = "min",
    frames_selection: str = "uniform",
    delete_after_use: bool = False,
):
    allowed_ids = allowed_bases = None
    if grounding_results_prefix is not None:
        allowed_ids, allowed_bases = build_allowed_sets_from_results(bucket, grounding_results_prefix)
    g1, g2, l, n_local = build_dino_transforms(global_size, local_size, local_crops)

    def to_views(img):
        views: List = [g1(img), g2(img)]
        for _ in range(n_local):
            views.append(l(img))
        return views

    ds = S3VideoIterableDataset(
        bucket=bucket, prefix=prefix, cache_dir=cache_dir, fps=fps, crop_mode=crop_mode, size=size,
        allowed_video_basenames=allowed_bases, allowed_video_ids=allowed_ids,
        transform=to_views,
        fps_map=train_json_fps_map,
        frames_per_video=frames_per_video,
        frames_strategy=frames_strategy,
        frames_selection=frames_selection,
        delete_after_use=delete_after_use,
    )
    # Collate into lists of tensors per view index
    def collate(batch):
        # batch is list of lists (views)
        num_views = len(batch[0])
        return [torch.stack([sample[i] for sample in batch], dim=0) for i in range(num_views)]
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers, collate_fn=collate)


