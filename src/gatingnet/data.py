"""Data preparation for association-only GatingNet training."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
import io
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import zipfile

import numpy as np
import pandas as pd

from .constants import FEATURE_COLUMNS, LABEL_COLUMN, META_COLUMNS
from .geometry import (
    center_xywh,
    cosine_similarity,
    estimate_camera_motion_by_frame,
    find_sequence_dirs,
    iou_xywh,
    parse_seqinfo_image_area,
)


@dataclass
class PairBuildConfig:
    det_to_gt_iou: float = 0.5
    neg_pos_ratio: float = 3.0
    max_neg_without_pos: int = 128
    max_pairs_per_frame: int = 2000
    max_candidates_per_track: int = 80
    pre_filter_maha_max: float = 36.0
    pre_filter_iou_min: float = 0.0
    frame_stride: int = 1
    hard_negative_ratio: float = 0.75
    min_hard_negatives: int = 8
    hard_neg_iou_min: float = 0.03
    hard_neg_maha_max: float = 9.0
    generate_det_if_missing: bool = False
    synthetic_det_recall: float = 0.92
    synthetic_det_fp_rate: float = 2.0
    synthetic_det_pos_noise: float = 6.0
    synthetic_det_size_noise: float = 3.0
    person_only: bool = True
    seed: int = 7


def _read_mot_file(path: Path, min_cols: int = 6) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(range(min_cols)))
    raw = path.read_bytes()
    if raw.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
            if not names:
                raise ValueError(f"ZIP file '{path}' does not contain a .txt file")
            with zf.open(names[0], "r") as fh:
                text = fh.read().decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(text), header=None)
    else:
        try:
            df = pd.read_csv(path, header=None)
        except UnicodeDecodeError:
            df = pd.read_csv(path, header=None, encoding="latin1")
        except pd.errors.ParserError:
            df = pd.read_csv(path, header=None, encoding="latin1", engine="python", on_bad_lines="skip")
    if df.shape[1] < min_cols:
        for idx in range(df.shape[1], min_cols):
            df[idx] = 0.0
    return df


def read_mot_gt(gt_path: Path, person_only: bool = True) -> pd.DataFrame:
    df = _read_mot_file(gt_path, min_cols=9)
    if df.empty:
        return pd.DataFrame(columns=["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"])
    df = df.iloc[:, :9].copy()
    df.columns = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]
    df["frame"] = df["frame"].astype(int)
    df["id"] = df["id"].astype(int)
    df[["x", "y", "w", "h", "conf", "cls", "vis"]] = df[
        ["x", "y", "w", "h", "conf", "cls", "vis"]
    ].astype(np.float32)
    df = df[df["conf"] > 0.0]
    if person_only:
        df = df[df["cls"] == 1]
    return df.reset_index(drop=True)


def read_mot_det(det_path: Path) -> pd.DataFrame:
    df = _read_mot_file(det_path, min_cols=7)
    if df.empty:
        return pd.DataFrame(columns=["frame", "x", "y", "w", "h", "conf"])
    df = df.iloc[:, :7].copy()
    df.columns = ["frame", "det_id", "x", "y", "w", "h", "conf"]
    df["frame"] = df["frame"].astype(int)
    df["det_id"] = df["det_id"].astype(int)
    df[["x", "y", "w", "h", "conf"]] = df[["x", "y", "w", "h", "conf"]].astype(np.float32)
    if (df["conf"] <= 0.0).all():
        df["conf"] = 1.0
    return df.reset_index(drop=True)


def _resolve_gt_path(seq_dir: Path) -> Path | None:
    candidates = [seq_dir / "gt" / "gt.txt", seq_dir / "gt.txt"]
    for path in candidates:
        if path.exists():
            return path
    return None


def _resolve_det_path(seq_dir: Path) -> Path | None:
    candidates = [seq_dir / "det" / "det.txt", seq_dir / "det.txt"]
    for path in candidates:
        if path.exists():
            return path
    return None


def _estimate_image_wh_from_gt(gt_df: pd.DataFrame) -> Tuple[float, float]:
    if gt_df.empty:
        return 1920.0, 1080.0
    width = float((gt_df["x"] + gt_df["w"]).max() + 5.0)
    height = float((gt_df["y"] + gt_df["h"]).max() + 5.0)
    return max(width, 64.0), max(height, 64.0)


def synthesize_det_from_gt(
    gt_df: pd.DataFrame,
    seq_name: str,
    cfg: PairBuildConfig,
    image_wh: Tuple[float, float],
) -> pd.DataFrame:
    """Generate pseudo detections when detector outputs are unavailable."""

    if gt_df.empty:
        return pd.DataFrame(columns=["frame", "det_id", "x", "y", "w", "h", "conf"])
    width, height = image_wh
    seq_seed = int(zlib.crc32(seq_name.encode("utf-8")) & 0xFFFFFFFF)
    rng = np.random.default_rng(cfg.seed ^ seq_seed)

    rows = []
    det_counter = 1
    for frame, frame_df in gt_df.groupby("frame"):
        # Positive detections around GT with jitter and occasional misses.
        for _, row in frame_df.iterrows():
            if float(rng.random()) > cfg.synthetic_det_recall:
                continue
            x = float(row["x"] + rng.normal(0.0, cfg.synthetic_det_pos_noise))
            y = float(row["y"] + rng.normal(0.0, cfg.synthetic_det_pos_noise))
            w = float(max(6.0, row["w"] + rng.normal(0.0, cfg.synthetic_det_size_noise)))
            h = float(max(6.0, row["h"] + rng.normal(0.0, cfg.synthetic_det_size_noise)))
            x = float(np.clip(x, 0.0, max(0.0, width - w - 1.0)))
            y = float(np.clip(y, 0.0, max(0.0, height - h - 1.0)))
            conf = float(rng.uniform(0.55, 0.99))
            rows.append([int(frame), det_counter, x, y, w, h, conf])
            det_counter += 1

        # Extra clutter detections to make gating non-trivial.
        fp_count = int(rng.poisson(cfg.synthetic_det_fp_rate))
        for _ in range(fp_count):
            w = float(rng.uniform(18.0, 120.0))
            h = float(rng.uniform(32.0, 240.0))
            x = float(rng.uniform(0.0, max(1.0, width - w - 1.0)))
            y = float(rng.uniform(0.0, max(1.0, height - h - 1.0)))
            conf = float(rng.uniform(0.2, 0.8))
            rows.append([int(frame), det_counter, x, y, w, h, conf])
            det_counter += 1

    out_df = pd.DataFrame(rows, columns=["frame", "det_id", "x", "y", "w", "h", "conf"])
    if out_df.empty:
        return pd.DataFrame(columns=["frame", "det_id", "x", "y", "w", "h", "conf"])
    out_df[["frame", "det_id"]] = out_df[["frame", "det_id"]].astype(int)
    out_df[["x", "y", "w", "h", "conf"]] = out_df[["x", "y", "w", "h", "conf"]].astype(np.float32)
    return out_df


def _greedy_det_to_gt_match(
    det_boxes: List[np.ndarray],
    gt_items: List[Tuple[int, np.ndarray]],
    iou_thr: float,
) -> Dict[int, int]:
    det_to_gt = {idx: -1 for idx in range(len(det_boxes))}
    if not det_boxes or not gt_items:
        return det_to_gt
    candidates = []
    for d_idx, d_box in enumerate(det_boxes):
        for g_idx, (tid, g_box) in enumerate(gt_items):
            iou = iou_xywh(d_box, g_box)
            if iou >= iou_thr:
                candidates.append((iou, d_idx, g_idx, tid))
    candidates.sort(key=lambda x: x[0], reverse=True)
    used_det = set()
    used_gt = set()
    for _, d_idx, g_idx, tid in candidates:
        if d_idx in used_det or g_idx in used_gt:
            continue
        used_det.add(d_idx)
        used_gt.add(g_idx)
        det_to_gt[d_idx] = tid
    return det_to_gt


def _consecutive_track_ages(gt: pd.DataFrame) -> Dict[Tuple[int, int], int]:
    ages: Dict[Tuple[int, int], int] = {}
    for tid, id_df in gt.groupby("id"):
        frames = sorted(id_df["frame"].tolist())
        age = 0
        prev = None
        for frame in frames:
            if prev is not None and frame == prev + 1:
                age += 1
            else:
                age = 1
            ages[(int(tid), int(frame))] = age
            prev = frame
    return ages


def _sample_negatives_with_hard_mining(
    neg_df: pd.DataFrame,
    target_count: int,
    cfg: PairBuildConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if target_count <= 0 or len(neg_df) == 0:
        return neg_df.iloc[0:0].copy()
    if len(neg_df) <= target_count:
        return neg_df.copy()

    work = neg_df.copy()
    work["other_id_flag"] = work["det_gt_id"] >= 0
    work["close_flag"] = (work["iou_pred"] >= cfg.hard_neg_iou_min) | (
        work["maha_dist"] <= cfg.hard_neg_maha_max
    )
    # Hard negatives are close distractors that belong to a different GT identity.
    work["hard_flag"] = work["close_flag"] & work["other_id_flag"]
    work["hardness"] = (
        work["iou_pred"].clip(lower=0.0)
        + (0.8 / (1.0 + work["maha_dist"].clip(lower=0.0)))
        + 0.25 * work["other_id_flag"].astype(np.float32)
        + 0.15 * work["det_conf"].clip(lower=0.0)
    )

    selected_parts: List[pd.DataFrame] = []
    selected_idx = set()

    hard_budget = int(round(target_count * cfg.hard_negative_ratio))
    hard_budget = int(np.clip(hard_budget, min(cfg.min_hard_negatives, target_count), target_count))
    hard_pool = work[work["hard_flag"]].sort_values("hardness", ascending=False)
    take_hard = min(hard_budget, len(hard_pool))
    if take_hard > 0:
        picked_hard = hard_pool.iloc[:take_hard]
        selected_parts.append(picked_hard)
        selected_idx.update(picked_hard.index.tolist())

    remaining = target_count - len(selected_idx)
    if remaining > 0:
        close_pool = work[work["close_flag"] & (~work.index.isin(selected_idx))].sort_values(
            "hardness", ascending=False
        )
        take_close = min(remaining, len(close_pool))
        if take_close > 0:
            picked_close = close_pool.iloc[:take_close]
            selected_parts.append(picked_close)
            selected_idx.update(picked_close.index.tolist())

    remaining = target_count - len(selected_idx)
    if remaining > 0:
        tail_pool = work[~work.index.isin(selected_idx)]
        if len(tail_pool) > remaining:
            weights = (tail_pool["hardness"] - float(tail_pool["hardness"].min()) + 1e-3).to_numpy(
                dtype=np.float64
            )
            probs = weights / max(1e-12, float(weights.sum()))
            chosen_idx = rng.choice(tail_pool.index.to_numpy(), size=remaining, replace=False, p=probs)
            picked_tail = tail_pool.loc[chosen_idx]
        else:
            picked_tail = tail_pool
        if len(picked_tail) > 0:
            selected_parts.append(picked_tail)

    if not selected_parts:
        return work.iloc[0:0].copy()[neg_df.columns]
    out = pd.concat(selected_parts, axis=0, ignore_index=False).sort_index()
    return out[neg_df.columns]


def build_pairs_for_sequence(seq_dir: Path, cfg: PairBuildConfig) -> pd.DataFrame:
    gt_path = _resolve_gt_path(seq_dir)
    det_path = _resolve_det_path(seq_dir)
    if gt_path is None:
        return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN])

    gt_df = read_mot_gt(gt_path, person_only=cfg.person_only)
    if gt_df.empty:
        return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN])
    if det_path is not None:
        det_df = read_mot_det(det_path)
    else:
        if not cfg.generate_det_if_missing:
            return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN])
        img_w, img_h = _estimate_image_wh_from_gt(gt_df)
        det_df = synthesize_det_from_gt(
            gt_df=gt_df,
            seq_name=seq_dir.name,
            cfg=cfg,
            image_wh=(img_w, img_h),
        )
    if det_df.empty:
        return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN])

    gt_by_frame: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for frame, frame_df in gt_df.groupby("frame"):
        gt_by_frame[int(frame)] = [
            (int(row["id"]), row[["x", "y", "w", "h"]].to_numpy(dtype=np.float32))
            for _, row in frame_df.iterrows()
        ]

    det_by_frame: Dict[int, List[np.ndarray]] = {}
    det_conf_by_frame: Dict[int, List[float]] = {}
    for frame, frame_df in det_df.groupby("frame"):
        det_by_frame[int(frame)] = [
            row[["x", "y", "w", "h"]].to_numpy(dtype=np.float32) for _, row in frame_df.iterrows()
        ]
        det_conf_by_frame[int(frame)] = [float(v) for v in frame_df["conf"].tolist()]

    ages = _consecutive_track_ages(gt_df)
    camera_motion = estimate_camera_motion_by_frame(gt_by_frame)
    image_area = parse_seqinfo_image_area(seq_dir)
    rng = np.random.default_rng(cfg.seed)

    all_frames = sorted(set(gt_by_frame.keys()) | set(det_by_frame.keys()))
    rows = []
    for frame in all_frames:
        if cfg.frame_stride > 1 and (frame % cfg.frame_stride != 0):
            continue
        prev_frame = frame - 1
        if prev_frame not in gt_by_frame:
            continue
        detections = det_by_frame.get(frame, [])
        if not detections:
            continue
        det_centers = np.stack([center_xywh(box) for box in detections], axis=0).astype(np.float32)
        det_confs = det_conf_by_frame[frame]
        gt_curr = gt_by_frame.get(frame, [])
        det_to_gt = _greedy_det_to_gt_match(detections, gt_curr, cfg.det_to_gt_iou)
        track_to_pos_det: Dict[int, List[int]] = {}
        for d_idx, gt_id in det_to_gt.items():
            if gt_id >= 0:
                track_to_pos_det.setdefault(int(gt_id), []).append(int(d_idx))
        crowd_density = (len(detections) / image_area) * 100000.0
        cam_motion_mag = float(np.linalg.norm(camera_motion.get(frame, np.zeros(2, dtype=np.float32))))

        frame_rows = []
        for track_id, prev_box in gt_by_frame[prev_frame]:
            prev_center = center_xywh(prev_box)
            prev2_box = None
            for tid, candidate in gt_by_frame.get(frame - 2, []):
                if tid == track_id:
                    prev2_box = candidate
                    break
            if prev2_box is None:
                velocity = camera_motion.get(prev_frame, np.zeros(2, dtype=np.float32)).astype(np.float32)
            else:
                velocity = center_xywh(prev_box) - center_xywh(prev2_box)
            speed = float(np.linalg.norm(velocity))
            pred_center = prev_center + velocity
            pred_w = float(prev_box[2])
            pred_h = float(prev_box[3])
            pred_box = np.array(
                [pred_center[0] - 0.5 * pred_w, pred_center[1] - 0.5 * pred_h, pred_w, pred_h],
                dtype=np.float32,
            )
            track_age = float(ages.get((track_id, prev_frame), 1))
            base_unc = 16.0 + 1.5 * speed + 8.0 / np.sqrt(max(track_age, 1.0))
            cov_x = float(base_unc + 0.05 * (pred_w**2))
            cov_y = float(base_unc + 0.05 * (pred_h**2))
            uncertainty = float(np.log(cov_x + cov_y + 1e-6))
            track_rows = []
            disp_all = det_centers - pred_center[None, :]
            quick_maha = (disp_all[:, 0] ** 2) / (cov_x + 1e-6) + (disp_all[:, 1] ** 2) / (cov_y + 1e-6)
            nearby_idx = np.where(quick_maha <= (cfg.pre_filter_maha_max * 4.0))[0]
            top_k = max(16, cfg.max_candidates_per_track * 3)
            if len(quick_maha) <= top_k:
                candidate_idx = np.arange(len(quick_maha), dtype=np.int32)
            else:
                kth = min(top_k - 1, len(quick_maha) - 1)
                nearest_idx = np.argpartition(quick_maha, kth)[:top_k]
                candidate_idx = nearest_idx
                if len(nearby_idx) > 0:
                    if len(nearby_idx) > top_k:
                        near_kth = min(top_k - 1, len(nearby_idx) - 1)
                        near_subset = nearby_idx[np.argpartition(quick_maha[nearby_idx], near_kth)[:top_k]]
                    else:
                        near_subset = nearby_idx
                    candidate_idx = np.concatenate([candidate_idx, near_subset], axis=0)
            pos_extra = track_to_pos_det.get(int(track_id), [])
            if pos_extra:
                candidate_idx = np.concatenate([candidate_idx, np.array(pos_extra, dtype=np.int32)], axis=0)
            candidate_idx = np.unique(candidate_idx.astype(np.int32))

            for det_idx in candidate_idx.tolist():
                det_box = detections[det_idx]
                det_conf = det_confs[det_idx]
                displacement = det_centers[det_idx] - pred_center
                dx = float(displacement[0])
                dy = float(displacement[1])
                maha = float((dx * dx) / (cov_x + 1e-6) + (dy * dy) / (cov_y + 1e-6))
                motion_cos = cosine_similarity(velocity, displacement)
                iou_pred = iou_xywh(pred_box, det_box)
                det_area = float(det_box[2] * det_box[3])
                pred_area = float(pred_w * pred_h + 1e-6)
                area_ratio = det_area / pred_area
                det_aspect = float(det_box[2] / max(1e-6, det_box[3]))
                pred_aspect = float(pred_w / max(1e-6, pred_h))
                aspect_diff = abs(det_aspect - pred_aspect)
                appearance_sim = 0.0
                det_gt_id = int(det_to_gt.get(det_idx, -1))
                label = 1.0 if det_gt_id == track_id else 0.0
                if label < 0.5 and maha > cfg.pre_filter_maha_max and iou_pred < cfg.pre_filter_iou_min:
                    continue
                hardness = float(iou_pred + 0.8 / (1.0 + maha) + 0.15 * det_conf + 0.2 * (det_gt_id >= 0))
                track_rows.append(
                    {
                        "seq": seq_dir.name,
                        "frame": int(frame),
                        "track_id": int(track_id),
                        "det_index": int(det_idx),
                        "iou_pred": float(iou_pred),
                        "maha_dist": float(maha),
                        "motion_cos": float(motion_cos),
                        "det_conf": float(det_conf),
                        "track_age": float(track_age),
                        "crowd_density": float(crowd_density),
                        "camera_motion": float(cam_motion_mag),
                        "uncertainty": float(uncertainty),
                        "speed": float(speed),
                        "area_ratio": float(area_ratio),
                        "aspect_diff": float(aspect_diff),
                        "appearance_sim": float(appearance_sim),
                        "cov_x": float(cov_x),
                        "cov_y": float(cov_y),
                        "dx": float(dx),
                        "dy": float(dy),
                        "abs_dx": float(abs(dx)),
                        "abs_dy": float(abs(dy)),
                        "det_gt_id": int(det_gt_id),
                        "hardness": hardness,
                        LABEL_COLUMN: float(label),
                    }
                )

            if not track_rows:
                continue
            track_df = pd.DataFrame(track_rows)
            if cfg.max_candidates_per_track > 0 and len(track_df) > cfg.max_candidates_per_track:
                pos_track = track_df[track_df[LABEL_COLUMN] > 0.5]
                neg_track = track_df[track_df[LABEL_COLUMN] <= 0.5].sort_values(
                    ["hardness", "iou_pred"], ascending=False
                )
                if len(pos_track) >= cfg.max_candidates_per_track:
                    picked = pos_track.sample(
                        n=cfg.max_candidates_per_track, random_state=int(rng.integers(0, 2**31 - 1))
                    )
                else:
                    neg_budget = cfg.max_candidates_per_track - len(pos_track)
                    picked = pd.concat([pos_track, neg_track.head(neg_budget)], axis=0, ignore_index=True)
                track_df = picked
            frame_rows.extend(track_df.to_dict("records"))

        if not frame_rows:
            continue

        frame_df = pd.DataFrame(frame_rows)
        pos_df = frame_df[frame_df[LABEL_COLUMN] > 0.5]
        neg_df = frame_df[frame_df[LABEL_COLUMN] <= 0.5]
        if len(pos_df) > 0:
            max_negs = int(max(1, round(cfg.neg_pos_ratio * len(pos_df))))
            neg_df = _sample_negatives_with_hard_mining(
                neg_df=neg_df, target_count=max_negs, cfg=cfg, rng=rng
            )
        else:
            neg_df = _sample_negatives_with_hard_mining(
                neg_df=neg_df, target_count=cfg.max_neg_without_pos, cfg=cfg, rng=rng
            )
        frame_df = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
        if len(frame_df) > cfg.max_pairs_per_frame:
            if len(pos_df) >= cfg.max_pairs_per_frame:
                frame_df = pos_df.sample(
                    n=cfg.max_pairs_per_frame, random_state=int(rng.integers(0, 2**31 - 1))
                )
            else:
                neg_budget = cfg.max_pairs_per_frame - len(pos_df)
                neg_cap = _sample_negatives_with_hard_mining(
                    neg_df=neg_df, target_count=neg_budget, cfg=cfg, rng=rng
                )
                frame_df = pd.concat([pos_df, neg_cap], axis=0, ignore_index=True)
        rows.append(frame_df)

    if not rows:
        return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN])
    out_df = pd.concat(rows, axis=0, ignore_index=True)
    return out_df[META_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN]]


def build_pairs_from_sequence_dirs(seq_dirs: Iterable[Path], cfg: PairBuildConfig) -> pd.DataFrame:
    seq_dirs = [Path(s) for s in seq_dirs]
    if not seq_dirs:
        raise FileNotFoundError("No sequence directories were provided.")
    seq_dfs = []
    for seq_dir in seq_dirs:
        seq_df = build_pairs_for_sequence(seq_dir, cfg)
        if not seq_df.empty:
            seq_dfs.append(seq_df)
    if not seq_dfs:
        raise RuntimeError("No training pairs were generated. Check GT/DET quality and thresholds.")
    return pd.concat(seq_dfs, axis=0, ignore_index=True)


def build_pairs_from_root(root_dir: Path, cfg: PairBuildConfig) -> pd.DataFrame:
    seq_dirs = find_sequence_dirs(root_dir)
    if not seq_dirs:
        raise FileNotFoundError(
            f"No MOT sequence directories found under '{root_dir}'. "
            "Expected structure: <seq>/gt/gt.txt and <seq>/det/det.txt"
        )
    return build_pairs_from_sequence_dirs(seq_dirs=seq_dirs, cfg=cfg)
