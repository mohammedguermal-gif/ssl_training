import os
import io
import cv2
import time
import math
import boto3
import random
import hashlib
from typing import List, Optional, Iterator, Dict

import torch
from torch.utils.data import IterableDataset, get_worker_info
from PIL import Image


VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def list_s3_videos(bucket: str, prefix: str) -> List[str]:
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.lower().endswith(VIDEO_EXTS) and not key.endswith("/"):
                keys.append(key)
    return keys


def safe_cache_path(cache_dir: str, s3_key: str) -> str:
    # Avoid very long paths, keep folder structure hashed
    h = hashlib.sha1(s3_key.encode("utf-8")).hexdigest()[:10]
    base = os.path.basename(s3_key)
    name = f"{h}__{base}"
    return os.path.join(cache_dir, name)


def ensure_local_from_s3(bucket: str, key: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    local_path = safe_cache_path(cache_dir, key)
    if os.path.isfile(local_path) and os.path.getsize(local_path) > 0:
        return local_path
    tmp_path = local_path + ".part"
    s3 = boto3.client("s3")
    s3.download_file(bucket, key, tmp_path)
    os.replace(tmp_path, local_path)
    return local_path


def resize_and_crop(frame, crop_mode: str, size: int):
    h, w = frame.shape[:2]
    if crop_mode == "none":
        return frame
    if crop_mode == "clip_center":
        scale = float(size) / float(min(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC)
        y0 = max((nh - size) // 2, 0)
        x0 = max((nw - size) // 2, 0)
        img = img[y0:y0 + size, x0:x0 + size]
        if img.shape[0] != size or img.shape[1] != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        return img
    if crop_mode == "random":
        scale = float(size) / float(min(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC)
        max_y = max(nh - size, 0)
        max_x = max(nw - size, 0)
        y0 = random.randint(0, max_y) if max_y > 0 else 0
        x0 = random.randint(0, max_x) if max_x > 0 else 0
        img = img[y0:y0 + size, x0:x0 + size]
        if img.shape[0] != size or img.shape[1] != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        return img
    if crop_mode == "letterbox":
        scale = float(size) / float(max(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_CUBIC)
        top = (size - nh) // 2
        bottom = size - nh - top
        left = (size - nw) // 2
        right = size - nw - left
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img
    return frame


class S3VideoIterableDataset(IterableDataset):
    def __init__(
        self,
        bucket: str,
        prefix: str,
        cache_dir: str = "/tmp/s3_video_cache",
        fps: int = 2,
        crop_mode: str = "clip_center",
        size: int = 336,
        transform=None,
        shuffle_videos: bool = True,
        allowed_video_basenames: Optional[set] = None,
        allowed_video_ids: Optional[set] = None,
        videos_per_cycle: int = 1,
        fps_map: Optional[Dict[str, float]] = None,
        frames_per_video: Optional[int] = None,
        frames_strategy: str = "min",
        frames_selection: str = "uniform",
        delete_after_use: bool = False,
    ):
        super().__init__()
        self.bucket = bucket
        self.prefix = prefix
        self.cache_dir = cache_dir
        self.fps = fps
        self.crop_mode = crop_mode
        self.size = size
        self.transform = transform
        self.shuffle_videos = shuffle_videos
        self._keys: Optional[List[str]] = None
        self.allowed_video_basenames = allowed_video_basenames  # e.g., {"video123.mp4"}
        self.allowed_video_ids = allowed_video_ids  # e.g., {"video123"}
        self.videos_per_cycle = max(1, int(videos_per_cycle))
        self.fps_map = fps_map or {}
        self.frames_per_video = int(frames_per_video) if frames_per_video is not None else None
        self.frames_strategy = frames_strategy if frames_strategy in ("min", "fixed") else "min"
        self._computed_len: Optional[int] = None
        self.frames_selection = frames_selection if frames_selection in ("uniform", "random") else "uniform"
        self.delete_after_use = bool(delete_after_use)

    def __len__(self) -> int:  # type: ignore[override]
        if self.frames_per_video is None:
            raise TypeError("Length undefined without frames_per_video (fps streaming mode)")
        if self._computed_len is not None:
            return self._computed_len
        keys = self._get_sharded_keys()
        if self.frames_strategy == "fixed":
            self._computed_len = self.frames_per_video * len(keys)
            return self._computed_len
        # frames_strategy == "min": sum min(K, decoded frames) per video
        total = 0
        for key in keys:
            local_path = ensure_local_from_s3(self.bucket, key, self.cache_dir)
            cap = cv2.VideoCapture(local_path)
            if not cap.isOpened():
                continue
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if nframes <= 0:
                continue
            total += min(self.frames_per_video, nframes)
        self._computed_len = total
        return total

    def _get_sharded_keys(self) -> List[str]:
        if self._keys is None:
            all_keys = list_s3_videos(self.bucket, self.prefix)
            # Filter by allowlists if provided
            if self.allowed_video_basenames or self.allowed_video_ids:
                filtered = []
                for k in all_keys:
                    base = os.path.basename(k)
                    stem, ext = os.path.splitext(base)
                    if self.allowed_video_basenames and base in self.allowed_video_basenames:
                        filtered.append(k)
                        continue
                    if self.allowed_video_ids and stem in self.allowed_video_ids:
                        filtered.append(k)
                        continue
                all_keys = filtered
            if self.shuffle_videos:
                random.shuffle(all_keys)
            self._keys = all_keys
        worker = get_worker_info()
        if worker is None:
            return self._keys or []
        # Shard keys across workers
        return (self._keys or [])[worker.id :: worker.num_workers]

    def __iter__(self) -> Iterator[torch.Tensor]:
        keys = self._get_sharded_keys()
        # If fixed frames per video is set and total length not yet computed, attempt to precompute once
        if self.frames_per_video is not None and self._computed_len is None:
            try:
                if self.frames_strategy == "fixed":
                    self._computed_len = self.frames_per_video * len(keys)
                else:
                    total_samples = 0
                    for key in keys:
                        local_path = ensure_local_from_s3(self.bucket, key, self.cache_dir)
                        cap = cv2.VideoCapture(local_path)
                        if not cap.isOpened():
                            continue
                        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        cap.release()
                        if nframes <= 0:
                            continue
                        total_samples += min(self.frames_per_video, nframes)
                    self._computed_len = total_samples
            except Exception:
                # Best-effort; continue streaming without cached length
                self._computed_len = None
        # Sequential mode (one video at a time)
        if self.videos_per_cycle <= 1:
            for key in keys:
                local_path = ensure_local_from_s3(self.bucket, key, self.cache_dir)
                cap = cv2.VideoCapture(local_path)
                if not cap.isOpened():
                    continue
                nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if self.frames_per_video is not None and nframes > 0:
                    # Fixed-K sampling per video
                    k = self.frames_per_video
                    num = k if (self.frames_strategy == "fixed" or nframes >= k) else nframes
                    if num > 0:
                        if self.frames_selection == "random":
                            if num >= nframes:
                                indices = list(range(nframes))
                            else:
                                indices = sorted(random.sample(range(nframes), num))
                        else:
                            if num == 1:
                                indices = [0]
                            else:
                                step = (nframes - 1) / float(num - 1)
                                indices = [int(round(i * step)) for i in range(num)]
                        while self.frames_strategy == "fixed" and len(indices) < k:
                            indices.append(indices[-1])
                        for fidx in indices:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
                            ret, frame = cap.read()
                            if not ret:
                                continue
                            frame = resize_and_crop(frame, self.crop_mode, self.size)
                            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                            if self.transform is not None:
                                yield self.transform(img)
                            else:
                                yield img
                else:
                    # FPS mode
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    if (not src_fps) or src_fps <= 0:
                        base = os.path.basename(key)
                        src_fps = float(self.fps_map.get(base, 0.0))
                    if self.fps <= 0 or src_fps <= 0:
                        interval = 1
                    else:
                        interval = max(int(round(src_fps / self.fps)), 1)
                    idx = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if idx % interval == 0:
                            frame = resize_and_crop(frame, self.crop_mode, self.size)
                            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                            if self.transform is not None:
                                yield self.transform(img)
                            else:
                                yield img
                        idx += 1
                cap.release()
                if self.delete_after_use:
                    try:
                        os.remove(local_path)
                    except Exception:
                        pass
            return

        # Round-robin mode: interleave frames from multiple videos
        key_idx = 0
        active: List[dict] = []

        def open_next() -> bool:
            nonlocal key_idx
            while key_idx < len(keys):
                k = keys[key_idx]
                key_idx += 1
                local_path = ensure_local_from_s3(self.bucket, k, self.cache_dir)
                cap = cv2.VideoCapture(local_path)
                if not cap.isOpened():
                    continue
                nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if self.frames_per_video is not None and nframes > 0:
                    k_frames = self.frames_per_video
                    num = k_frames if (self.frames_strategy == "fixed" or nframes >= k_frames) else nframes
                    if num <= 0:
                        cap.release()
                        continue
                    if self.frames_selection == "random":
                        if num >= nframes:
                            indices = list(range(nframes))
                        else:
                            indices = sorted(random.sample(range(nframes), num))
                    else:
                        if num == 1:
                            indices = [0]
                        else:
                            step = (nframes - 1) / float(num - 1)
                            indices = [int(round(i * step)) for i in range(num)]
                    while self.frames_strategy == "fixed" and len(indices) < k_frames:
                        indices.append(indices[-1])
                    active.append({"cap": cap, "indices": indices, "ptr": 0, "fps_mode": False, "local_path": local_path})
                else:
                    src_fps = cap.get(cv2.CAP_PROP_FPS)
                    if (not src_fps) or src_fps <= 0:
                        base = os.path.basename(k)
                        src_fps = float(self.fps_map.get(base, 0.0))
                    if self.fps <= 0 or src_fps <= 0:
                        interval = 1
                    else:
                        interval = max(int(round(src_fps / self.fps)), 1)
                    active.append({"cap": cap, "idx": 0, "interval": interval, "fps_mode": True, "local_path": local_path})
                return True
            return False

        # Preload up to videos_per_cycle
        for _ in range(self.videos_per_cycle):
            if not open_next():
                break

        while active:
            state = active.pop(0)
            cap = state["cap"]
            if state.get("fps_mode", False):
                idx = state["idx"]
                interval = state["interval"]
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        cap.release()
                        if self.delete_after_use:
                            try:
                                os.remove(state.get("local_path", ""))
                            except Exception:
                                pass
                        cap = None
                        break
                    if idx % interval == 0:
                        frame = resize_and_crop(frame, self.crop_mode, self.size)
                        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        if self.transform is not None:
                            yield self.transform(img)
                        else:
                            yield img
                        idx += 1
                        break
                    idx += 1
                if cap is not None:
                    state["cap"] = cap
                    state["idx"] = idx
                    active.append(state)
                else:
                    open_next()
            else:
                indices = state["indices"]
                ptr = state["ptr"]
                if ptr >= len(indices):
                    cap.release()
                    if self.delete_after_use:
                        try:
                            os.remove(state.get("local_path", ""))
                        except Exception:
                            pass
                    cap = None
                    open_next()
                else:
                    fidx = indices[ptr]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
                    ret, frame = cap.read()
                    if not ret:
                        state["ptr"] = ptr + 1
                        active.append(state)
                        continue
                    frame = resize_and_crop(frame, self.crop_mode, self.size)
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if self.transform is not None:
                        yield self.transform(img)
                    else:
                        yield img
                    state["ptr"] = ptr + 1
                    active.append(state)


