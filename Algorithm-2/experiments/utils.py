from __future__ import annotations

import csv
import json
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def min_max(values: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    low = float(np.min(values))
    high = float(np.max(values))
    if math.isclose(low, high):
        return np.ones_like(values, dtype=np.float32)
    return ((values - low) / (high - low + eps)).astype(np.float32)


def zscore_clip(values: np.ndarray, scale: float = 3.0, eps: float = 1.0e-8) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    mean = float(values.mean()) if values.size else 0.0
    std = float(values.std()) if values.size else 1.0
    clipped = np.clip((values - mean) / (std + eps), -scale, scale)
    return (clipped / scale).astype(np.float32)


def safe_softmax(scores: np.ndarray, mask: np.ndarray | None = None, temperature: float = 1.0) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64).copy()
    if mask is not None:
        scores[~mask.astype(bool)] = -np.inf
    valid = np.isfinite(scores)
    if not np.any(valid):
        if mask is not None and np.any(mask):
            out = mask.astype(np.float64)
            return (out / out.sum()).astype(np.float32)
        return np.full_like(scores, 1.0 / max(len(scores), 1), dtype=np.float32)
    scores[valid] = scores[valid] / max(temperature, 1.0e-6)
    max_score = np.max(scores[valid])
    exp_scores = np.zeros_like(scores, dtype=np.float64)
    exp_scores[valid] = np.exp(scores[valid] - max_score)
    denom = exp_scores.sum()
    if denom <= 0:
        exp_scores[valid] = 1.0 / valid.sum()
    else:
        exp_scores /= denom
    return exp_scores.astype(np.float32)


def allocate_integer_budget(scores: np.ndarray, total: int, capacities: Sequence[int]) -> List[int]:
    capacities_arr = np.asarray(capacities, dtype=np.int32)
    if total <= 0 or capacities_arr.sum() <= 0:
        return [0 for _ in capacities_arr]
    total = min(int(total), int(capacities_arr.sum()))
    scores = np.asarray(scores, dtype=np.float64)
    scores = np.maximum(scores, 0.0)
    if scores.sum() <= 0:
        scores = capacities_arr.astype(np.float64)
    scores = scores / max(float(scores.sum()), 1.0e-12)
    raw = scores * total
    alloc = np.floor(raw).astype(np.int32)
    alloc = np.minimum(alloc, capacities_arr)

    while int(alloc.sum()) < total:
        residual = raw - alloc
        residual[alloc >= capacities_arr] = -np.inf
        idx = int(np.argmax(residual))
        if not np.isfinite(residual[idx]):
            break
        alloc[idx] += 1
    while int(alloc.sum()) > total:
        idx = int(np.argmax(alloc))
        alloc[idx] -= 1
    return alloc.astype(int).tolist()


def write_json(path: str | Path, data: Dict) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def write_csv(path: str | Path, rows: List[Dict], fieldnames: Sequence[str] | None = None) -> None:
    rows = rows or []
    if fieldnames is None:
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def timer() -> Iterator[Dict[str, float]]:
    state = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield state
    finally:
        state["seconds"] = time.perf_counter() - start
