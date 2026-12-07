from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.constants import FEATURE_COLUMNS, GEOM_COLUMNS, LABEL_COLUMN
from gatingnet.eval import load_model

try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None


METHODS = ["IoU Gate", "Mahalanobis", "DIoU", "IoU+Motion", "GatingNet"]


def safe_div(n: float, d: float) -> float:
    return float(n / d) if d > 0 else 0.0


def default_experiment_paths(root: Path) -> Dict[str, Path]:
    return {
        "MOT17_DPM": root / "realworld_smoke" / "MOT17_DPM",
        "MOT17_FRCNN": root / "realworld_smoke" / "MOT17_FRCNN",
        "MOT17_SDP": root / "realworld_smoke" / "MOT17_SDP",
        "MOT20": root / "realworld_mot20_smoke2" / "MOT20",
        "DanceTrack": root / "realworld_dance_smoke" / "DanceTrack",
    }


def thresholds_from_scores(scores: np.ndarray, num_q: int = 300) -> np.ndarray:
    qs = np.linspace(0.001, 0.999, num_q)
    ths = np.unique(np.quantile(scores, qs))
    if len(ths) == 0:
        return np.array([0.0], dtype=np.float32)
    return ths.astype(np.float32)


def keep_from_scores(scores: np.ndarray, thr: float, direction: str) -> np.ndarray:
    if direction == "high":
        return scores >= thr
    if direction == "low":
        return scores <= thr
    raise ValueError(f"Unknown direction: {direction}")


def binary_metrics(labels: np.ndarray, keep: np.ndarray) -> Dict[str, float]:
    labels_b = labels.astype(bool)
    keep_b = keep.astype(bool)
    tp = float(np.sum(keep_b & labels_b))
    fp = float(np.sum(keep_b & (~labels_b)))
    fn = float(np.sum((~keep_b) & labels_b))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    reduction = 1.0 - float(np.mean(keep_b))
    return {
        "candidate_precision": precision,
        "candidate_recall": recall,
        "candidate_f1": f1,
        "candidate_reduction": reduction,
    }


def pick_best_threshold(scores: np.ndarray, labels: np.ndarray, direction: str) -> float:
    ths = thresholds_from_scores(scores, num_q=300)
    best_f1 = -1.0
    best_thr = float(ths[0] if direction == "high" else ths[-1])
    for thr in ths:
        keep = keep_from_scores(scores, float(thr), direction)
        f1 = binary_metrics(labels, keep)["candidate_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def tune_methods(train_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    y = train_df[LABEL_COLUMN].to_numpy(dtype=np.int32)
    iou = train_df["iou_pred"].to_numpy(dtype=np.float32)
    maha = train_df["maha_dist"].to_numpy(dtype=np.float32)
    motion = ((train_df["motion_cos"].to_numpy(dtype=np.float32) + 1.0) * 0.5).clip(0.0, 1.0)

    iou_thr = pick_best_threshold(iou, y, "high")
    maha_thr = pick_best_threshold(maha, y, "low")

    dist_penalty = np.sqrt(np.clip(maha, 0.0, None))
    dist_penalty = dist_penalty / (1.0 + dist_penalty)

    best_diou = {"alpha": 0.5, "thr": 0.0, "f1": -1.0}
    for alpha in [0.25, 0.5, 0.75, 1.0, 1.25]:
        s = iou - alpha * dist_penalty
        thr = pick_best_threshold(s, y, "high")
        f1 = binary_metrics(y, s >= thr)["candidate_f1"]
        if f1 > best_diou["f1"]:
            best_diou = {"alpha": float(alpha), "thr": float(thr), "f1": float(f1)}

    best_im = {"w_iou": 0.7, "thr": 0.0, "f1": -1.0}
    for w_iou in np.linspace(0.2, 0.9, 8):
        s = (w_iou * iou) + ((1.0 - w_iou) * motion)
        thr = pick_best_threshold(s, y, "high")
        f1 = binary_metrics(y, s >= thr)["candidate_f1"]
        if f1 > best_im["f1"]:
            best_im = {"w_iou": float(w_iou), "thr": float(thr), "f1": float(f1)}

    return {
        "IoU Gate": {"thr": float(iou_thr), "direction": "high"},
        "Mahalanobis": {"thr": float(maha_thr), "direction": "low"},
        "DIoU": {"alpha": best_diou["alpha"], "thr": best_diou["thr"], "direction": "high"},
        "IoU+Motion": {"w_iou": best_im["w_iou"], "thr": best_im["thr"], "direction": "high"},
    }


def _hungarian_or_greedy(cost: np.ndarray) -> List[Tuple[int, int]]:
    if cost.size == 0:
        return []
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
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


def evaluate_assignment_with_scores(
    df: pd.DataFrame,
    keep: np.ndarray,
    score: np.ndarray,
    direction: str,
    invalid_cost: float = 1e9,
) -> Dict[str, float]:
    tp = 0.0
    fp = 0.0
    fn = 0.0

    work = df[["seq", "frame", "track_id", "det_index", LABEL_COLUMN]].copy()
    work["keep"] = keep.astype(bool)
    work["score"] = score.astype(np.float64)

    for (_, _), frame_df in work.groupby(["seq", "frame"]):
        tracks = sorted(frame_df["track_id"].unique().tolist())
        dets = sorted(frame_df["det_index"].unique().tolist())
        if not tracks or not dets:
            continue
        t_map = {t: i for i, t in enumerate(tracks)}
        d_map = {d: j for j, d in enumerate(dets)}
        cost = np.full((len(tracks), len(dets)), invalid_cost, dtype=np.float64)

        for row in frame_df.itertuples(index=False):
            if not bool(row.keep):
                continue
            if direction == "high":
                c = -float(row.score)
            else:
                c = float(row.score)
            ti = t_map[int(row.track_id)]
            dj = d_map[int(row.det_index)]
            if c < cost[ti, dj]:
                cost[ti, dj] = c

        assignments = _hungarian_or_greedy(cost)
        pred_pairs = set()
        for r, c in assignments:
            if cost[r, c] >= invalid_cost:
                continue
            pred_pairs.add((tracks[r], dets[c]))

        gt_pairs = set()
        for row in frame_df.itertuples(index=False):
            if int(row.label) == 1:
                gt_pairs.add((int(row.track_id), int(row.det_index)))

        tp += len(pred_pairs & gt_pairs)
        fp += len(pred_pairs - gt_pairs)
        fn += len(gt_pairs - pred_pairs)

    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2 * p * r, p + r)
    return {"assoc_precision": p, "assoc_recall": r, "assoc_f1": f1}


def gatingnet_scores(df: pd.DataFrame, ckpt: Path, batch_size: int) -> np.ndarray:
    device = torch.device("cpu")
    model, mean, std = load_model(ckpt_path=ckpt, device=device)
    x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    x = (x - mean) / std
    geom = df[GEOM_COLUMNS].to_numpy(dtype=np.float32)
    x_t = torch.from_numpy(x)
    g_t = torch.from_numpy(geom)
    vals: List[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(df), batch_size):
            e = min(s + batch_size, len(df))
            out = model(x_t[s:e], g_t[s:e])
            vals.append(out["validity"].cpu().numpy())
    return np.concatenate(vals, axis=0).astype(np.float32)


def evaluate_dataset(exp_name: str, exp_dir: Path, batch_size: int) -> List[Dict[str, object]]:
    train_csv = exp_dir / "pairs_train.csv"
    val_csv = exp_dir / "pairs_val.csv"
    ckpt = exp_dir / "gatingnet.pt"
    if not (train_csv.exists() and val_csv.exists() and ckpt.exists()):
        raise FileNotFoundError(f"Missing files for {exp_name} in {exp_dir}")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    y_val = val_df[LABEL_COLUMN].to_numpy(dtype=np.int32)

    tuned = tune_methods(train_df)
    rows: List[Dict[str, object]] = []

    iou = val_df["iou_pred"].to_numpy(dtype=np.float32)
    maha = val_df["maha_dist"].to_numpy(dtype=np.float32)
    motion = ((val_df["motion_cos"].to_numpy(dtype=np.float32) + 1.0) * 0.5).clip(0.0, 1.0)
    dist_penalty = np.sqrt(np.clip(maha, 0.0, None))
    dist_penalty = dist_penalty / (1.0 + dist_penalty)

    score_map = {
        "IoU Gate": (iou, tuned["IoU Gate"]["thr"], "high"),
        "Mahalanobis": (maha, tuned["Mahalanobis"]["thr"], "low"),
        "DIoU": (
            iou - float(tuned["DIoU"]["alpha"]) * dist_penalty,
            tuned["DIoU"]["thr"],
            "high",
        ),
        "IoU+Motion": (
            float(tuned["IoU+Motion"]["w_iou"]) * iou + (1.0 - float(tuned["IoU+Motion"]["w_iou"])) * motion,
            tuned["IoU+Motion"]["thr"],
            "high",
        ),
    }

    for method in ["IoU Gate", "Mahalanobis", "DIoU", "IoU+Motion"]:
        s, thr, direction = score_map[method]
        keep = keep_from_scores(s, float(thr), direction)
        cand = binary_metrics(y_val, keep)
        assoc = evaluate_assignment_with_scores(val_df, keep, s, direction)
        rows.append({"Dataset": exp_name, "Method": method, **cand, **assoc})

    g_val = gatingnet_scores(val_df, ckpt, batch_size=batch_size)
    keep = g_val >= 0.5
    cand = binary_metrics(y_val, keep)
    assoc = evaluate_assignment_with_scores(val_df, keep, g_val, direction="high")
    rows.append({"Dataset": exp_name, "Method": "GatingNet", **cand, **assoc})
    return rows


def fmt_pct(x: float) -> str:
    return f"{100.0 * float(x):.2f}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare association-only Hungarian performance across gating methods on MOT + DanceTrack."
    )
    p.add_argument("--experiments-root", type=Path, default=Path("experiments"))
    p.add_argument("--out-dir", type=Path, default=Path("experiments/association_compare_mot_dance"))
    p.add_argument("--batch-size", type=int, default=4096)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exp_map = default_experiment_paths(args.experiments_root)

    rows: List[Dict[str, object]] = []
    for dataset, exp_dir in exp_map.items():
        print(f"[eval] {dataset}")
        rows.extend(evaluate_dataset(dataset, exp_dir, batch_size=args.batch_size))

    df = pd.DataFrame(rows)
    out_csv = args.out_dir / "association_compare.csv"
    out_md = args.out_dir / "association_compare.md"
    out_json = args.out_dir / "association_compare.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    rep = df.copy()
    for c in [
        "candidate_precision",
        "candidate_recall",
        "candidate_f1",
        "candidate_reduction",
        "assoc_precision",
        "assoc_recall",
        "assoc_f1",
    ]:
        rep[c] = rep[c].map(fmt_pct)
    out_md.write_text(rep.to_markdown(index=False) + "\n", encoding="utf-8")

    macro = (
        df.groupby("Method")[
            [
                "candidate_precision",
                "candidate_recall",
                "candidate_f1",
                "candidate_reduction",
                "assoc_precision",
                "assoc_recall",
                "assoc_f1",
            ]
        ]
        .mean()
        .reset_index()
        .sort_values("assoc_f1", ascending=False)
        .reset_index(drop=True)
    )
    macro_csv = args.out_dir / "association_compare_macro.csv"
    macro_md = args.out_dir / "association_compare_macro.md"
    macro.to_csv(macro_csv, index=False)
    macro_rep = macro.copy()
    for c in [
        "candidate_precision",
        "candidate_recall",
        "candidate_f1",
        "candidate_reduction",
        "assoc_precision",
        "assoc_recall",
        "assoc_f1",
    ]:
        macro_rep[c] = macro_rep[c].map(fmt_pct)
    macro_md.write_text(macro_rep.to_markdown(index=False) + "\n", encoding="utf-8")

    winner = macro.iloc[0].to_dict() if len(macro) else {}
    summary = {
        "winner_by_assoc_f1_macro": winner.get("Method", None),
        "winner_assoc_f1_macro": float(winner.get("assoc_f1", 0.0)),
        "paths": {
            "per_dataset_csv": str(out_csv),
            "per_dataset_md": str(out_md),
            "macro_csv": str(macro_csv),
            "macro_md": str(macro_md),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

