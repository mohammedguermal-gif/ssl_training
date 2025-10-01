import os
import io
import gzip
import json
import boto3
import random
import hashlib
from typing import List, Optional, Iterator, Callable, Any

import torch
from torch.utils.data import IterableDataset, get_worker_info


JSON_EXTS = (".json", ".jsonl", ".ndjson", ".json.gz", ".jsonl.gz", ".ndjson.gz")


def list_s3_json_keys(bucket: str, prefix: str) -> List[str]:
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            low = key.lower()
            if low.endswith(JSON_EXTS) and not key.endswith("/"):
                keys.append(key)
    return keys


def read_s3_object(bucket: str, key: str) -> bytes:
    s3 = boto3.client("s3")
    resp = s3.get_object(Bucket=bucket, Key=key)
    return resp["Body"].read()


def iter_json_records_from_bytes(data: bytes, key: str) -> Iterator[Any]:
    key_l = key.lower()
    if key_l.endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
            raw = f.read()
    else:
        raw = data

    if key_l.endswith((".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz")):
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
        return

    # .json or .json.gz – may be an object or an array
    obj = json.loads(raw)
    if isinstance(obj, list):
        for item in obj:
            yield item
    else:
        yield obj


class S3JSONIterableDataset(IterableDataset):
    def __init__(
        self,
        bucket: str,
        prefix: str,
        shuffle_files: bool = True,
        transform: Optional[Callable[[Any], Any]] = None,
        filter_fn: Optional[Callable[[Any], bool]] = None,
        max_files: Optional[int] = None,
    ):
        super().__init__()
        self.bucket = bucket
        self.prefix = prefix
        self.shuffle_files = shuffle_files
        self.transform = transform
        self.filter_fn = filter_fn
        self.max_files = max_files
        self._keys: Optional[List[str]] = None

    def _sharded_keys(self) -> List[str]:
        if self._keys is None:
            keys = list_s3_json_keys(self.bucket, self.prefix)
            if self.shuffle_files:
                random.shuffle(keys)
            if self.max_files is not None:
                keys = keys[: self.max_files]
            self._keys = keys
        worker = get_worker_info()
        if worker is None:
            return self._keys or []
        return (self._keys or [])[worker.id :: worker.num_workers]

    def __iter__(self) -> Iterator[Any]:
        keys = self._sharded_keys()
        for key in keys:
            blob = read_s3_object(self.bucket, key)
            for rec in iter_json_records_from_bytes(blob, key):
                if self.filter_fn is not None and not self.filter_fn(rec):
                    continue
                if self.transform is not None:
                    yield self.transform(rec)
                else:
                    yield rec



