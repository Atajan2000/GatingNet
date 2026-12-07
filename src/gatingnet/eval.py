"""Association-only evaluation for GatingNet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .constants import FEATURE_COLUMNS, GEOM_COLUMNS, LABEL_COLUMN
from .model import GatingNet

try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None


def _safe_div(n: float, d: float) -> float:
    return float(n / d) if d > 0 else 0.0


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    order = np.argsort(-scores)
    labels = labels[order]
    tp = np.cumsum(labels == 1)
    fp = np.cumsum(labels == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(np.sum(labels == 1)), 1)
    ap = 0.0
    prev_recall = 0.0
    for p, r in zip(precision, recall):
        ap += p * max(0.0, r - prev_recall)
        prev_recall = r
    return float(ap)


class InferenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, mean: np.ndarray, std: np.ndarray):
        x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        self.x = ((x - mean) / std).astype(np.float32)
        self.geom = df[GEOM_COLUMNS].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.geom[idx]


def load_model(ckpt_path: Path, device: torch.device) -> Tuple[GatingNet, np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    h = ckpt["model_hparams"]
    model = GatingNet(
        input_dim=h["input_dim"],
        hidden_dim=h["hidden_dim"],
        dropout=h["dropout"],
        gate_logit_scale=h.get("gate_logit_scale", 2.0),
        keep_temperature=h.get("keep_temperature", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    mean = np.array(ckpt["scaler"]["mean"], dtype=np.float32)
    std = np.array(ckpt["scaler"]["std"], dtype=np.float32)
    return model, mean, std


def run_inference(df: pd.DataFrame, ckpt_path: Path, batch_size: int = 4096) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std = load_model(ckpt_path, device=device)
    ds = InferenceDataset(df, mean=mean, std=std)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    all_validity = []
    all_threshold = []
    all_keep = []
    all_radius = []
    all_ratio = []
    all_angle = []
    with torch.no_grad():
        for x, geom in loader:
            out = model(x.to(device), geom.to(device))
            validity = out["validity"].cpu().numpy()
            threshold = out["threshold"].cpu().numpy()
            keep = validity >= threshold
            all_validity.append(validity)
            all_threshold.append(threshold)
            all_keep.append(keep.astype(np.float32))
            all_radius.append(out["gate_radius"].cpu().numpy())
            all_ratio.append(out["gate_ratio"].cpu().numpy())
            all_angle.append(out["gate_angle"].cpu().numpy())
    df = df.copy()
    df["validity"] = np.concatenate(all_validity, axis=0)
    df["adaptive_threshold"] = np.concatenate(all_threshold, axis=0)
    df["keep"] = np.concatenate(all_keep, axis=0).astype(bool)
    df["gate_radius"] = np.concatenate(all_radius, axis=0)
    df["gate_ratio"] = np.concatenate(all_ratio, axis=0)
    df["gate_angle"] = np.concatenate(all_angle, axis=0)
    return df


def evaluate_candidate_metrics(df: pd.DataFrame) -> Dict[str, float]:
    labels = df[LABEL_COLUMN].to_numpy(dtype=np.int32)
    keep = df["keep"].to_numpy(dtype=bool)
    validity = df["validity"].to_numpy(dtype=np.float32)
    tp = float(np.sum((labels == 1) & keep))
    fp = float(np.sum((labels == 0) & keep))
    fn = float(np.sum((labels == 1) & (~keep)))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    reduction = 1.0 - float(np.mean(keep))
    neg_keep_rate = _safe_div(float(np.sum((labels == 0) & keep)), float(np.sum(labels == 0)))
    ap = average_precision(labels=labels, scores=validity)
    return {
        "candidate_precision": precision,
        "candidate_recall": recall,
        "candidate_f1": f1,
        "candidate_reduction": reduction,
        "negative_keep_rate": neg_keep_rate,
        "average_precision": ap,
    }


def _hungarian_or_greedy(cost: np.ndarray) -> List[Tuple[int, int]]:
    if cost.size == 0:
        return []
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
    # Fallback greedy if scipy is unavailable.
    triples = [(cost[r, c], r, c) for r in range(cost.shape[0]) for c in range(cost.shape[1])]
    triples.sort(key=lambda x: x[0])
    used_r = set()
    used_c = set()
    out = []
    for _, r, c in triples:
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        out.append((r, c))
    return out


def evaluate_assignment_metrics(df: pd.DataFrame, invalid_cost: float = 1e6) -> Dict[str, float]:
    tp = 0.0
    fp = 0.0
    fn = 0.0

    group_cols = ["seq", "frame"]
    for _, frame_df in df.groupby(group_cols):
        tracks = sorted(frame_df["track_id"].unique().tolist())
        dets = sorted(frame_df["det_index"].unique().tolist())
        if not tracks or not dets:
            continue
        t_map = {t: i for i, t in enumerate(tracks)}
        d_map = {d: j for j, d in enumerate(dets)}
        cost = np.full((len(tracks), len(dets)), invalid_cost, dtype=np.float32)
        for row in frame_df.itertuples(index=False):
            if bool(row.keep):
                cost[t_map[row.track_id], d_map[row.det_index]] = min(
                    cost[t_map[row.track_id], d_map[row.det_index]],
                    1.0 - float(row.validity),
                )
        assignments = _hungarian_or_greedy(cost)
        pred_pairs = set()
        for r, c in assignments:
            if cost[r, c] >= invalid_cost:
                continue
            pred_pairs.add((tracks[r], dets[c]))

        gt_pairs = set()
        for row in frame_df.itertuples(index=False):
            if int(row.label) == 1:
                gt_pairs.add((row.track_id, row.det_index))
        frame_tp = len(pred_pairs & gt_pairs)
        frame_fp = len(pred_pairs - gt_pairs)
        frame_fn = len(gt_pairs - pred_pairs)
        tp += frame_tp
        fp += frame_fp
        fn += frame_fn

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "assoc_precision": precision,
        "assoc_recall": recall,
        "assoc_f1": f1,
    }


def evaluate_from_files(
    pair_csv: Path,
    ckpt_path: Path,
    out_json: Path | None = None,
    batch_size: int = 4096,
) -> Dict[str, float]:
    df = pd.read_csv(pair_csv)
    enriched_df = run_inference(df, ckpt_path=ckpt_path, batch_size=batch_size)
    cand = evaluate_candidate_metrics(enriched_df)
    assoc = evaluate_assignment_metrics(enriched_df)
    metrics = {**cand, **assoc}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics

