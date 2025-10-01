import os
import io
import cv2
import json
import math
import boto3
import pickle
import random
from typing import List, Dict, Any, Iterator, Optional, Tuple

import torch
from torch.utils.data import IterableDataset, get_worker_info
from PIL import Image


IGNORE_ACTIONS = {"normal", "Normal", "Travail Employe", "Travail produit"}


def ensure_local_from_s3(bucket: str, key: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    local_name = key.replace("/", "__")
    local_path = os.path.join(cache_dir, local_name)
    if os.path.isfile(local_path) and os.path.getsize(local_path) > 0:
        return local_path
    tmp = local_path + ".part"
    s3 = boto3.client("s3")
    s3.download_file(bucket, key, tmp)
    os.replace(tmp, local_path)
    return local_path


def load_train_json(bucket: str, key: str) -> Dict[str, Any]:
    s3 = boto3.client("s3")
    obj = s3.get_object(Bucket=bucket, Key=key)
    data = obj["Body"].read()
    return json.loads(data)


def intersect_span(a: Tuple[float, float], b: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    s = max(a[0], b[0])
    e = min(a[1], b[1])
    if e > s:
        return (s, e)
    return None


def seconds_to_frame_range(span: Tuple[float, float], fps: float, inclusive_end: bool = True) -> Tuple[int, int]:
    start_idx = max(int(math.floor(span[0] * fps)), 0)
    if inclusive_end:
        end_idx = int(math.ceil(span[1] * fps)) - 1
    else:
        end_idx = int(math.floor(span[1] * fps))
    end_idx = max(end_idx, start_idx)
    return start_idx, end_idx


def extract_bbox(val: Any, img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
    # Try common formats: dict with bbox/xyxy/xywh, or list/tuple
    if isinstance(val, dict):
        if "bbox" in val:
            v = val["bbox"]
        elif all(k in val for k in ("x1", "y1", "x2", "y2")):
            v = [val["x1"], val["y1"], val["x2"], val["y2"]]
        elif all(k in val for k in ("x", "y", "w", "h")):
            x = val["x"]; y = val["y"]; w = val["w"]; h = val["h"]
            return _clip_xyxy((int(x), int(y), int(x + w), int(y + h)), img_w, img_h)
        else:
            v = None
    else:
        v = val
    if isinstance(v, (list, tuple)) and len(v) >= 4:
        x1, y1, x2, y2 = v[0], v[1], v[2], v[3]
        # Heuristic: if x2<x1 or y2<y1 treat as xywh
        if x2 < x1 or y2 < y1:
            x, y, w, h = x1, y1, x2, y2
            return _clip_xyxy((int(x), int(y), int(x + w), int(y + h)), img_w, img_h)
        return _clip_xyxy((int(x1), int(y1), int(x2), int(y2)), img_w, img_h)
    return None


def _clip_xyxy(b: Tuple[int, int, int, int], img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w, x2))
    y2 = max(0, min(img_h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def crop_frame(frame, bbox: Optional[Tuple[int, int, int, int]], size: Optional[int]):
    if bbox is None:
        if size is None:
            return frame
        return cv2.resize(frame, (size, size), interpolation=cv2.INTER_CUBIC)
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    if size is not None:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    return crop


class S3ActionTrackDataset(IterableDataset):
    def __init__(
        self,
        bucket: str,
        videos_prefix: str,
        results_prefix: str,
        pkl_prefix: str,
        train_json_key: str,
        cache_dir: str = "/tmp/s3_cache",
        use_bbox: bool = True,
        resize_to: Optional[int] = 336,
        transform=None,
        min_overlap_seconds: float = 0.0,
        pad_frames: int = 0,
        inclusive_end: bool = True,
    ):
        super().__init__()
        self.bucket = bucket
        self.videos_prefix = videos_prefix.rstrip("/") + "/"
        self.results_prefix = results_prefix.rstrip("/") + "/"
        self.pkl_prefix = pkl_prefix.rstrip("/") + "/"
        self.train_json_key = train_json_key
        self.cache_dir = cache_dir
        self.use_bbox = use_bbox
        self.resize_to = resize_to
        self.transform = transform
        self.min_overlap_seconds = min_overlap_seconds
        self.pad_frames = max(0, int(pad_frames))
        self.inclusive_end = bool(inclusive_end)

        # Load train.json mapping
        self.train_meta = load_train_json(bucket, train_json_key)
        # Build per-video action spans and fps
        self.video_actions: Dict[str, Dict[str, Any]] = {}
        for vid_key, meta in self.train_meta.items():  # vid_key like "video_id.mp4"
            fps = float(meta.get("fps", 0.0))
            actions_raw: Dict[str, List[List[float]]] = meta.get("actions_timespans", {})
            actions = {
                name: spans
                for name, spans in actions_raw.items()
                if name not in IGNORE_ACTIONS and isinstance(spans, list) and len(spans) > 0
            }
            if fps > 0 and actions:
                self.video_actions[vid_key] = {"fps": fps, "actions": actions}

        # Build index of records lazily in __iter__
        self._records: Optional[List[Dict[str, Any]]] = None

    def _build_records(self) -> List[Dict[str, Any]]:
        # List results json in prefix
        s3 = boto3.client("s3")
        paginator = s3.get_paginator("list_objects_v2")
        keys: List[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.results_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("_results.json"):
                    keys.append(key)

        random.shuffle(keys)
        records: List[Dict[str, Any]] = []
        for res_key in keys:
            base = os.path.basename(res_key)
            # Expect format: video_id.mp4_results.json
            if not base.endswith("_results.json"):
                continue
            vid_mp4 = base[:-len("_results.json")]
            if vid_mp4 not in self.video_actions:
                continue
            video_id = vid_mp4[:-4] if vid_mp4.endswith(".mp4") else vid_mp4
            actions_info = self.video_actions[vid_mp4]

            # Load results json
            local_res = ensure_local_from_s3(self.bucket, res_key, self.cache_dir)
            with open(local_res, "rb") as f:
                res_list = json.load(f)
            if not isinstance(res_list, list) or len(res_list) == 0:
                continue

            # Build track spans
            track_spans: List[Tuple[str, Tuple[float, float]]] = []
            for d in res_list:
                if not isinstance(d, dict):
                    continue
                if "track_id" in d and "timespan" in d and isinstance(d["timespan"], (list, tuple)) and len(d["timespan"]) == 2:
                    track_spans.append((str(d["track_id"]), (float(d["timespan"][0]), float(d["timespan"][1]))))
            if not track_spans:
                continue

            # For each action span intersect with track span
            fps = float(actions_info["fps"])
            for action_name, spans in actions_info["actions"].items():
                for a_span in spans:
                    a_t = (float(a_span[0]), float(a_span[1]))
                    for track_id, t_span in track_spans:
                        inter = intersect_span(a_t, t_span)
                        if inter is None:
                            continue
                        if (inter[1] - inter[0]) < self.min_overlap_seconds:
                            continue
                        records.append({
                            "video_id": video_id,
                            "video_key": f"{self.videos_prefix}{video_id}.mp4",
                            "pkl_key": f"{self.pkl_prefix}{video_id}.pkl",
                            "track_id": track_id,
                            "action_name": action_name,
                            "timespan": inter,
                            "fps": fps,
                        })
        return records

    def _get_records_sharded(self) -> List[Dict[str, Any]]:
        if self._records is None:
            self._records = self._build_records()
        worker = get_worker_info()
        if worker is None:
            return self._records
        return self._records[worker.id :: worker.num_workers]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        records = self._get_records_sharded()
        for rec in records:
            video_path = ensure_local_from_s3(self.bucket, rec["video_key"], self.cache_dir)
            pkl_path = ensure_local_from_s3(self.bucket, rec["pkl_key"], self.cache_dir)
            # Load pkl once per record (can be optimized with cache)
            with open(pkl_path, "rb") as f:
                per_frame: List[Dict[str, Any]] = pickle.load(f)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                continue
            fps = rec["fps"]
            start_f, end_f = seconds_to_frame_range(rec["timespan"], fps, inclusive_end=self.inclusive_end)
            # Optional pad to absorb off-by-one mismatches
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if self.pad_frames > 0 and total_frames > 0:
                start_f = max(0, start_f - self.pad_frames)
                end_f = min(total_frames - 1, end_f + self.pad_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

            frames: List[Any] = []
            frame_idx = start_f
            while frame_idx <= end_f:
                ret, frame = cap.read()
                if not ret:
                    break
                bbox = None
                if self.use_bbox and 0 <= frame_idx < len(per_frame):
                    frame_dict = per_frame[frame_idx]
                    # keys may be str or int
                    val = frame_dict.get(rec["track_id"]) if rec["track_id"] in frame_dict else frame_dict.get(int(rec["track_id"]) if rec["track_id"].isdigit() else rec["track_id"])  # type: ignore
                    if val is None and str(rec["track_id"]) in frame_dict:
                        val = frame_dict[str(rec["track_id"])]
                    if val is not None:
                        bbox = extract_bbox(val, frame.shape[1], frame.shape[0])
                crop = crop_frame(frame, bbox, self.resize_to)
                img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if self.transform is not None:
                    img = self.transform(img)
                frames.append(img)
                frame_idx += 1
            cap.release()

            yield {
                "video_id": rec["video_id"],
                "track_id": rec["track_id"],
                "action_name": rec["action_name"],
                "timespan": rec["timespan"],
                "fps": rec["fps"],
                "frames": frames,
            }


