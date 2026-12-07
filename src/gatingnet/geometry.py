"""Geometry and MOT helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


def xywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def center_xywh(box: np.ndarray) -> np.ndarray:
    x, y, w, h = box.astype(np.float32)
    return np.array([x + 0.5 * w, y + 0.5 * h], dtype=np.float32)


def iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = a_area + b_area - inter + 1e-8
    return float(inter / union)


def parse_seqinfo_image_area(seq_dir: Path) -> float:
    seqinfo = seq_dir / "seqinfo.ini"
    if not seqinfo.exists():
        return 1920.0 * 1080.0
    width = None
    height = None
    for line in seqinfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("imWidth="):
            width = float(line.split("=", 1)[1].strip())
        elif line.startswith("imHeight="):
            height = float(line.split("=", 1)[1].strip())
    if width is None or height is None:
        return 1920.0 * 1080.0
    return max(1.0, width * height)


def estimate_camera_motion_by_frame(
    gt_by_frame: Dict[int, List[Tuple[int, np.ndarray]]]
) -> Dict[int, np.ndarray]:
    camera_motion: Dict[int, np.ndarray] = {}
    all_frames = sorted(gt_by_frame.keys())
    if not all_frames:
        return camera_motion
    camera_motion[all_frames[0]] = np.zeros(2, dtype=np.float32)
    for frame in all_frames[1:]:
        prev = frame - 1
        if prev not in gt_by_frame:
            camera_motion[frame] = np.zeros(2, dtype=np.float32)
            continue
        prev_map = {tid: box for tid, box in gt_by_frame[prev]}
        shifts = []
        for tid, cur_box in gt_by_frame.get(frame, []):
            old = prev_map.get(tid)
            if old is None:
                continue
            shifts.append(center_xywh(cur_box) - center_xywh(old))
        if shifts:
            camera_motion[frame] = np.median(np.stack(shifts, axis=0), axis=0).astype(np.float32)
        else:
            camera_motion[frame] = np.zeros(2, dtype=np.float32)
    return camera_motion


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    an = float(np.linalg.norm(a))
    bn = float(np.linalg.norm(b))
    if an < 1e-8 or bn < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (an * bn + 1e-8))


def find_sequence_dirs(root_dir: Path) -> List[Path]:
    seq_dirs = []
    seen = set()
    for gt_path in root_dir.rglob("gt.txt"):
        if gt_path.parent.name == "gt":
            seq_dir = gt_path.parent.parent
        else:
            seq_dir = gt_path.parent
        key = str(seq_dir.resolve())
        if key not in seen:
            seen.add(key)
            seq_dirs.append(seq_dir)
    return sorted(seq_dirs)
