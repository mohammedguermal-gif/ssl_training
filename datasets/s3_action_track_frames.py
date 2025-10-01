import os
import cv2
import json
import boto3
from typing import List, Dict, Any, Iterator, Optional

import torch
from torch.utils.data import IterableDataset, get_worker_info
from PIL import Image

from .s3_action_track import (
    ensure_local_from_s3,
    load_train_json,
    intersect_span,
    seconds_to_frame_range,
    extract_bbox,
    crop_frame,
    IGNORE_ACTIONS,
)


class S3ActionTrackFrameDataset(IterableDataset):
    """
    Yields one frame at a time with its action label.

    Each sample is a dict with keys:
      - image: transformed tensor or PIL.Image
      - action_name: str
      - video_id: str
      - track_id: str
      - frame_idx: int (absolute index within video)
      - timestamp_sec: float
      - bbox: (x1,y1,x2,y2) or None
    """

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
        self.video_actions: Dict[str, Dict[str, Any]] = {}
        for vid_key, meta in self.train_meta.items():
            fps = float(meta.get("fps", 0.0))
            actions_raw: Dict[str, List[List[float]]] = meta.get("actions_timespans", {})
            actions = {
                name: spans
                for name, spans in actions_raw.items()
                if name not in IGNORE_ACTIONS and isinstance(spans, list) and len(spans) > 0
            }
            if fps > 0 and actions:
                self.video_actions[vid_key] = {"fps": fps, "actions": actions}

        self._result_keys: Optional[List[str]] = None

    def _sharded_result_keys(self) -> List[str]:
        if self._result_keys is None:
            s3 = boto3.client("s3")
            paginator = s3.get_paginator("list_objects_v2")
            keys: List[str] = []
            for page in paginator.paginate(Bucket=self.bucket, Prefix=self.results_prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.endswith("_results.json"):
                        keys.append(key)
            self._result_keys = keys
        worker = get_worker_info()
        if worker is None:
            return self._result_keys or []
        return (self._result_keys or [])[worker.id :: worker.num_workers]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        result_keys = self._sharded_result_keys()
        for res_key in result_keys:
            base = os.path.basename(res_key)
            if not base.endswith("_results.json"):
                continue
            vid_mp4 = base[:-len("_results.json")]
            if vid_mp4 not in self.video_actions:
                continue
            video_id = vid_mp4[:-4] if vid_mp4.endswith(".mp4") else vid_mp4
            actions_info = self.video_actions[vid_mp4]
            fps = float(actions_info["fps"])

            local_res = ensure_local_from_s3(self.bucket, res_key, self.cache_dir)
            with open(local_res, "rb") as f:
                res_list = json.load(f)
            if not isinstance(res_list, list) or len(res_list) == 0:
                continue

            track_spans = []
            for d in res_list:
                if isinstance(d, dict) and "track_id" in d and "timespan" in d and isinstance(d["timespan"], (list, tuple)) and len(d["timespan"]) == 2:
                    track_spans.append((str(d["track_id"]), (float(d["timespan"][0]), float(d["timespan"][1]))))
            if not track_spans:
                continue

            video_key = f"{self.videos_prefix}{video_id}.mp4"
            pkl_key = f"{self.pkl_prefix}{video_id}.pkl"
            video_path = ensure_local_from_s3(self.bucket, video_key, self.cache_dir)
            pkl_path = ensure_local_from_s3(self.bucket, pkl_key, self.cache_dir)

            # Load detections (list of per-frame dicts)
            import pickle
            with open(pkl_path, "rb") as f:
                per_frame: List[Dict[str, Any]] = pickle.load(f)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                continue

            for action_name, spans in actions_info["actions"].items():
                for a_span in spans:
                    a_t = (float(a_span[0]), float(a_span[1]))
                    for track_id, t_span in track_spans:
                        inter = intersect_span(a_t, t_span)
                        if inter is None:
                            continue
                        if (inter[1] - inter[0]) < self.min_overlap_seconds:
                            continue
                        start_f, end_f = seconds_to_frame_range(inter, fps, inclusive_end=self.inclusive_end)
                        # Optional pad
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        if self.pad_frames > 0 and total_frames > 0:
                            start_f = max(0, start_f - self.pad_frames)
                            end_f = min(total_frames - 1, end_f + self.pad_frames)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
                        frame_idx = start_f
                        while frame_idx <= end_f:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            bbox = None
                            if self.use_bbox and 0 <= frame_idx < len(per_frame):
                                frame_dict = per_frame[frame_idx]
                                val = frame_dict.get(track_id)
                                if val is None and track_id.isdigit():
                                    val = frame_dict.get(int(track_id))  # type: ignore
                                if val is None and str(track_id) in frame_dict:
                                    val = frame_dict[str(track_id)]
                                if val is not None:
                                    bbox = extract_bbox(val, frame.shape[1], frame.shape[0])
                            crop = crop_frame(frame, bbox, self.resize_to)
                            img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                            if self.transform is not None:
                                img = self.transform(img)
                            yield {
                                "image": img,
                                "action_name": action_name,
                                "video_id": video_id,
                                "track_id": track_id,
                                "frame_idx": frame_idx,
                                "timestamp_sec": frame_idx / fps if fps > 0 else 0.0,
                                "bbox": bbox,
                            }
                            frame_idx += 1
            cap.release()


