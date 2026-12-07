from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.constants import FEATURE_COLUMNS, GEOM_COLUMNS, LABEL_COLUMN
from gatingnet.eval import load_model


METHOD_IOU = "IoU Gate"
METHOD_MAHA = "Mahalanobis"
METHOD_DIOU = "DIoU"
METHOD_IOU_MOTION = "IoU+Motion"
METHOD_GATINGNET = "GatingNet"


def safe_div(n: float, d: float) -> float:
    return float(n / d) if d > 0 else 0.0


def keep_from_scores(scores: np.ndarray, thr: float, direction: str) -> np.ndarray:
    if direction == "high":
        return scores >= thr
    if direction == "low":
        return scores <= thr
    raise ValueError(f"Unknown direction: {direction}")


def thresholds_from_scores(scores: np.ndarray, num_q: int = 300) -> np.ndarray:
    qs = np.linspace(0.001, 0.999, num_q)
    ths = np.unique(np.quantile(scores, qs))
    if len(ths) == 0:
        return np.array([0.0], dtype=np.float32)
    return ths.astype(np.float32)


def binary_metrics(labels: np.ndarray, keep: np.ndarray) -> Dict[str, float]:
    labels_b = labels.astype(bool)
    keep_b = keep.astype(bool)
    tp = float(np.sum(keep_b & labels_b))
    fp = float(np.sum(keep_b & (~labels_b)))
    fn = float(np.sum((~keep_b) & labels_b))
    recall = safe_div(tp, tp + fn)
    precision = safe_div(tp, tp + fp)
    f1 = safe_div(2 * precision * recall, precision + recall)
    reduction = 1.0 - float(np.mean(keep_b))
    return {
        "true_match_recall": recall,
        "false_reject": 1.0 - recall,
        "candidate_reduction": reduction,
        "precision": precision,
        "f1": f1,
    }


def compute_metrics(df: pd.DataFrame, keep: np.ndarray, runtime_s: float) -> Dict[str, float]:
    labels = df[LABEL_COLUMN].to_numpy(dtype=np.int32)
    m = binary_metrics(labels=labels, keep=keep)
    track_instances = max(1, int(df[["seq", "frame", "track_id"]].drop_duplicates().shape[0]))
    m["avg_candidates_per_track"] = float(np.sum(keep.astype(bool)) / track_instances)
    m["runtime_s"] = runtime_s
    return m


def pick_best_threshold(scores: np.ndarray, labels: np.ndarray, direction: str) -> Tuple[float, float]:
    ths = thresholds_from_scores(scores, num_q=300)
    best_f1 = -1.0
    best_thr = float(ths[0]) if len(ths) else 0.0
    for thr in ths:
        keep = keep_from_scores(scores, float(thr), direction=direction)
        f1 = binary_metrics(labels=labels, keep=keep)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def threshold_for_target_recall(
    scores: np.ndarray,
    labels: np.ndarray,
    direction: str,
    target_recall: float,
) -> float:
    ths = thresholds_from_scores(scores, num_q=400)
    best_thr = float(ths[0] if direction == "high" else ths[-1])
    best_reduction = -1.0
    best_precision = -1.0
    for thr in ths:
        keep = keep_from_scores(scores, float(thr), direction=direction)
        m = binary_metrics(labels=labels, keep=keep)
        if m["true_match_recall"] + 1e-12 < target_recall:
            continue
        if (m["candidate_reduction"] > best_reduction) or (
            abs(m["candidate_reduction"] - best_reduction) < 1e-12 and m["precision"] > best_precision
        ):
            best_reduction = m["candidate_reduction"]
            best_precision = m["precision"]
            best_thr = float(thr)
    return best_thr


def threshold_for_target_reduction(
    scores: np.ndarray,
    labels: np.ndarray,
    direction: str,
    target_reduction: float,
) -> float:
    ths = thresholds_from_scores(scores, num_q=500)
    best_thr = float(ths[0] if direction == "high" else ths[-1])
    best_abs_gap = float("inf")
    best_recall = -1.0
    best_precision = -1.0
    for thr in ths:
        keep = keep_from_scores(scores, float(thr), direction=direction)
        m = binary_metrics(labels=labels, keep=keep)
        gap = abs(m["candidate_reduction"] - target_reduction)
        if (gap < best_abs_gap) or (
            abs(gap - best_abs_gap) < 1e-12
            and (m["true_match_recall"] > best_recall or (
                abs(m["true_match_recall"] - best_recall) < 1e-12 and m["precision"] > best_precision
            ))
        ):
            best_abs_gap = gap
            best_recall = m["true_match_recall"]
            best_precision = m["precision"]
            best_thr = float(thr)
    return best_thr


def measure_runtime(
    fn: Callable[[], object],
    repeats: int,
    warmup: int,
    sync: Callable[[], None] | None = None,
) -> float:
    for _ in range(max(0, warmup)):
        _ = fn()
        if sync is not None:
            sync()
    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        _ = fn()
        if sync is not None:
            sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return float(np.median(times))


def tune_methods(train_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    y = train_df[LABEL_COLUMN].to_numpy(dtype=np.int32)
    iou = train_df["iou_pred"].to_numpy(dtype=np.float32)
    maha = train_df["maha_dist"].to_numpy(dtype=np.float32)
    motion = ((train_df["motion_cos"].to_numpy(dtype=np.float32) + 1.0) * 0.5).clip(0.0, 1.0)

    iou_t, _ = pick_best_threshold(iou, y, direction="high")
    maha_t, _ = pick_best_threshold(maha, y, direction="low")

    dist_penalty = np.sqrt(np.clip(maha, 0.0, None))
    dist_penalty = dist_penalty / (1.0 + dist_penalty)
    best_diou = {"alpha": 0.5, "thr": 0.0, "f1": -1.0}
    for alpha in [0.25, 0.5, 0.75, 1.0, 1.25]:
        score = iou - alpha * dist_penalty
        thr, f1 = pick_best_threshold(score, y, direction="high")
        if f1 > best_diou["f1"]:
            best_diou = {"alpha": float(alpha), "thr": float(thr), "f1": float(f1)}

    best_im = {"w_iou": 0.7, "thr": 0.0, "f1": -1.0}
    for w_iou in np.linspace(0.2, 0.9, 8):
        score = (w_iou * iou) + ((1.0 - w_iou) * motion)
        thr, f1 = pick_best_threshold(score, y, direction="high")
        if f1 > best_im["f1"]:
            best_im = {"w_iou": float(w_iou), "thr": float(thr), "f1": float(f1)}

    return {
        METHOD_IOU: {"thr": float(iou_t)},
        METHOD_MAHA: {"thr": float(maha_t)},
        METHOD_DIOU: {"alpha": best_diou["alpha"], "thr": best_diou["thr"]},
        METHOD_IOU_MOTION: {"w_iou": best_im["w_iou"], "thr": best_im["thr"]},
    }


@dataclass
class GatingNetPrepared:
    model: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray
    x_np: np.ndarray
    geom_np: np.ndarray
    x_dev: torch.Tensor
    geom_dev: torch.Tensor
    margin_np: np.ndarray


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is not available.")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {name}")


def run_model_batches(
    model: torch.nn.Module,
    x: torch.Tensor,
    geom: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    margins: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            end = min(start + batch_size, x.shape[0])
            out = model(x[start:end], geom[start:end])
            margins.append(out["validity"] - out["threshold"])
    return torch.cat(margins, dim=0)


def prepare_gatingnet(
    df: pd.DataFrame,
    ckpt_path: Path,
    device: torch.device,
    batch_size: int,
) -> GatingNetPrepared:
    model, mean, std = load_model(ckpt_path=ckpt_path, device=device)
    x_np = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    x_np = (x_np - mean) / std
    geom_np = df[GEOM_COLUMNS].to_numpy(dtype=np.float32)
    x_dev = torch.from_numpy(x_np).to(device)
    geom_dev = torch.from_numpy(geom_np).to(device)
    margins_t = run_model_batches(model=model, x=x_dev, geom=geom_dev, batch_size=batch_size)
    margin_np = margins_t.detach().cpu().numpy()
    return GatingNetPrepared(
        model=model,
        mean=mean,
        std=std,
        x_np=x_np,
        geom_np=geom_np,
        x_dev=x_dev,
        geom_dev=geom_dev,
        margin_np=margin_np,
    )


def method_scores_for_split(
    df: pd.DataFrame,
    tuned: Dict[str, Dict[str, float]],
    gating_margin: np.ndarray | None = None,
) -> Dict[str, Tuple[np.ndarray, str]]:
    iou = df["iou_pred"].to_numpy(dtype=np.float32)
    maha = df["maha_dist"].to_numpy(dtype=np.float32)
    motion = ((df["motion_cos"].to_numpy(dtype=np.float32) + 1.0) * 0.5).clip(0.0, 1.0)

    alpha = tuned[METHOD_DIOU]["alpha"]
    dist_penalty = np.sqrt(np.clip(maha, 0.0, None))
    dist_penalty = dist_penalty / (1.0 + dist_penalty)
    diou = iou - alpha * dist_penalty

    w_iou = tuned[METHOD_IOU_MOTION]["w_iou"]
    im = (w_iou * iou) + ((1.0 - w_iou) * motion)

    out = {
        METHOD_IOU: (iou, "high"),
        METHOD_MAHA: (maha, "low"),
        METHOD_DIOU: (diou, "high"),
        METHOD_IOU_MOTION: (im, "high"),
    }
    if gating_margin is not None:
        out[METHOD_GATINGNET] = (gating_margin.astype(np.float32), "high")
    return out


def runtime_classical(
    method: str,
    val_df: pd.DataFrame,
    val_score: np.ndarray,
    direction: str,
    threshold: float,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> Dict[str, float]:
    sync = torch.cuda.synchronize if device.type == "cuda" else None

    if device.type == "cuda":
        score_dev = torch.from_numpy(val_score.astype(np.float32)).to(device)

        def infer_only() -> int:
            if direction == "high":
                keep = score_dev >= threshold
            else:
                keep = score_dev <= threshold
            return int(keep.sum().item())

    else:

        def infer_only() -> int:
            if direction == "high":
                keep = val_score >= threshold
            else:
                keep = val_score <= threshold
            return int(np.sum(keep))

    if method == METHOD_IOU:

        def end_to_end() -> int:
            score = val_df["iou_pred"].to_numpy(dtype=np.float32)
            if device.type == "cuda":
                score_t = torch.from_numpy(score).to(device)
                keep = score_t >= threshold
                return int(keep.sum().item())
            keep = score >= threshold
            return int(np.sum(keep))

    elif method == METHOD_MAHA:

        def end_to_end() -> int:
            score = val_df["maha_dist"].to_numpy(dtype=np.float32)
            if device.type == "cuda":
                score_t = torch.from_numpy(score).to(device)
                keep = score_t <= threshold
                return int(keep.sum().item())
            keep = score <= threshold
            return int(np.sum(keep))

    elif method == METHOD_DIOU:
        alpha = float(val_df.attrs["diou_alpha"])

        def end_to_end() -> int:
            iou = val_df["iou_pred"].to_numpy(dtype=np.float32)
            maha = val_df["maha_dist"].to_numpy(dtype=np.float32)
            dist_penalty = np.sqrt(np.clip(maha, 0.0, None))
            dist_penalty = dist_penalty / (1.0 + dist_penalty)
            score = iou - alpha * dist_penalty
            if device.type == "cuda":
                score_t = torch.from_numpy(score).to(device)
                keep = score_t >= threshold
                return int(keep.sum().item())
            keep = score >= threshold
            return int(np.sum(keep))

    else:
        w_iou = float(val_df.attrs["iou_motion_w_iou"])

        def end_to_end() -> int:
            iou = val_df["iou_pred"].to_numpy(dtype=np.float32)
            motion = ((val_df["motion_cos"].to_numpy(dtype=np.float32) + 1.0) * 0.5).clip(0.0, 1.0)
            score = (w_iou * iou) + ((1.0 - w_iou) * motion)
            if device.type == "cuda":
                score_t = torch.from_numpy(score).to(device)
                keep = score_t >= threshold
                return int(keep.sum().item())
            keep = score >= threshold
            return int(np.sum(keep))

    rt_infer = measure_runtime(infer_only, repeats=repeats, warmup=warmup, sync=sync)
    rt_e2e = measure_runtime(end_to_end, repeats=repeats, warmup=warmup, sync=sync)
    return {"runtime_inference_s": rt_infer, "runtime_end_to_end_s": rt_e2e}


def runtime_gatingnet(
    val_df: pd.DataFrame,
    prepared: GatingNetPrepared,
    batch_size: int,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> Dict[str, float]:
    sync = torch.cuda.synchronize if device.type == "cuda" else None

    def infer_only() -> int:
        margins = run_model_batches(
            model=prepared.model,
            x=prepared.x_dev,
            geom=prepared.geom_dev,
            batch_size=batch_size,
        )
        keep = margins >= 0.0
        return int(keep.sum().item())

    def end_to_end() -> int:
        x_np = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        x_np = (x_np - prepared.mean) / prepared.std
        geom_np = val_df[GEOM_COLUMNS].to_numpy(dtype=np.float32)
        x_dev = torch.from_numpy(x_np).to(device)
        geom_dev = torch.from_numpy(geom_np).to(device)
        margins = run_model_batches(model=prepared.model, x=x_dev, geom=geom_dev, batch_size=batch_size)
        keep = margins >= 0.0
        return int(keep.sum().item())

    rt_infer = measure_runtime(infer_only, repeats=max(3, repeats // 2), warmup=warmup, sync=sync)
    rt_e2e = measure_runtime(end_to_end, repeats=max(3, repeats // 2), warmup=warmup, sync=sync)
    return {"runtime_inference_s": rt_infer, "runtime_end_to_end_s": rt_e2e}


def format_report(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["true_match_recall", "false_reject", "candidate_reduction", "precision", "f1"]:
        if col in out.columns:
            out[col] = (100.0 * out[col]).map(lambda v: f"{v:.2f}")
    for col in ["avg_candidates_per_track"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v:.3f}")
    for col in ["runtime_s", "runtime_inference_s", "runtime_end_to_end_s"]:
        if col in out.columns:
            out[col] = (1000.0 * out[col]).map(lambda v: f"{v:.3f}")
    for col in ["runtime_ms_per_pair", "runtime_ms_per_frame", "runtime_ms_per_sequence"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v:.6f}")
    return out


def build_curve_rows(
    dataset: str,
    method: str,
    scores: np.ndarray,
    labels: np.ndarray,
    direction: str,
    num_thresholds: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    ths = thresholds_from_scores(scores, num_q=num_thresholds)
    for thr in ths:
        keep = keep_from_scores(scores, float(thr), direction=direction)
        m = binary_metrics(labels=labels, keep=keep)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "threshold": float(thr),
                **m,
            }
        )
    return rows


def evaluate_dataset(
    exp_name: str,
    exp_dir: Path,
    device: torch.device,
    batch_size: int,
    runtime_repeats: int,
    runtime_warmup: int,
    target_recall: float,
    target_reduction: float,
    curve_thresholds: int,
) -> Tuple[
    List[Dict[str, object]],
    List[Dict[str, object]],
    List[Dict[str, object]],
    List[Dict[str, object]],
    List[Dict[str, object]],
]:
    train_csv = exp_dir / "pairs_train.csv"
    val_csv = exp_dir / "pairs_val.csv"
    ckpt = exp_dir / "gatingnet.pt"
    if not (train_csv.exists() and val_csv.exists() and ckpt.exists()):
        raise FileNotFoundError(f"Missing files for experiment '{exp_name}' in {exp_dir}")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    labels_train = train_df[LABEL_COLUMN].to_numpy(dtype=np.int32)
    labels_val = val_df[LABEL_COLUMN].to_numpy(dtype=np.int32)
    n_pairs = int(len(val_df))
    n_frames = int(val_df[["seq", "frame"]].drop_duplicates().shape[0])
    n_sequences = int(val_df["seq"].nunique())

    tuned = tune_methods(train_df)
    val_df.attrs["diou_alpha"] = tuned[METHOD_DIOU]["alpha"]
    val_df.attrs["iou_motion_w_iou"] = tuned[METHOD_IOU_MOTION]["w_iou"]

    gnet_train = prepare_gatingnet(
        df=train_df,
        ckpt_path=ckpt,
        device=device,
        batch_size=batch_size,
    )
    gnet_val = prepare_gatingnet(
        df=val_df,
        ckpt_path=ckpt,
        device=device,
        batch_size=batch_size,
    )

    train_scores = method_scores_for_split(train_df, tuned=tuned, gating_margin=gnet_train.margin_np)
    val_scores = method_scores_for_split(val_df, tuned=tuned, gating_margin=gnet_val.margin_np)

    default_rows: List[Dict[str, object]] = []
    matched_recall_rows: List[Dict[str, object]] = []
    matched_reduction_rows: List[Dict[str, object]] = []
    curve_rows: List[Dict[str, object]] = []
    runtime_rows: List[Dict[str, object]] = []

    for method in [METHOD_IOU, METHOD_MAHA, METHOD_DIOU, METHOD_IOU_MOTION, METHOD_GATINGNET]:
        score_train, direction = train_scores[method]
        score_val, _ = val_scores[method]

        if method == METHOD_GATINGNET:
            thr_default = 0.0
            rt = runtime_gatingnet(
                val_df=val_df,
                prepared=gnet_val,
                batch_size=batch_size,
                device=device,
                repeats=runtime_repeats,
                warmup=runtime_warmup,
            )
        else:
            thr_default = float(tuned[method]["thr"])
            rt = runtime_classical(
                method=method,
                val_df=val_df,
                val_score=score_val,
                direction=direction,
                threshold=thr_default,
                device=device,
                repeats=runtime_repeats,
                warmup=runtime_warmup,
            )

        keep_default = keep_from_scores(score_val, thr_default, direction=direction)
        m_default = compute_metrics(df=val_df, keep=keep_default, runtime_s=rt["runtime_inference_s"])
        default_rows.append(
            {
                "dataset": exp_name,
                "method": method,
                "threshold_source": "train_best_f1" if method != METHOD_GATINGNET else "margin>=0",
                "threshold": thr_default,
                **m_default,
            }
        )

        runtime_rows.append(
            {
                "dataset": exp_name,
                "method": method,
                "device": device.type,
                "n_pairs": n_pairs,
                "n_frames": n_frames,
                "n_sequences": n_sequences,
                "runtime_inference_s": rt["runtime_inference_s"],
                "runtime_end_to_end_s": rt["runtime_end_to_end_s"],
                "runtime_ms_per_pair": (1000.0 * rt["runtime_inference_s"]) / max(1, n_pairs),
                "runtime_ms_per_frame": (1000.0 * rt["runtime_inference_s"]) / max(1, n_frames),
                "runtime_ms_per_sequence": (1000.0 * rt["runtime_inference_s"]) / max(1, n_sequences),
            }
        )

        thr_r = threshold_for_target_recall(
            scores=score_train,
            labels=labels_train,
            direction=direction,
            target_recall=target_recall,
        )
        keep_r = keep_from_scores(score_val, thr_r, direction=direction)
        m_r = compute_metrics(df=val_df, keep=keep_r, runtime_s=rt["runtime_inference_s"])
        matched_recall_rows.append(
            {
                "dataset": exp_name,
                "method": method,
                "target_recall": target_recall,
                "threshold": thr_r,
                **m_r,
            }
        )

        thr_c = threshold_for_target_reduction(
            scores=score_train,
            labels=labels_train,
            direction=direction,
            target_reduction=target_reduction,
        )
        keep_c = keep_from_scores(score_val, thr_c, direction=direction)
        m_c = compute_metrics(df=val_df, keep=keep_c, runtime_s=rt["runtime_inference_s"])
        matched_reduction_rows.append(
            {
                "dataset": exp_name,
                "method": method,
                "target_candidate_reduction": target_reduction,
                "threshold": thr_c,
                **m_c,
            }
        )

        curve_rows.extend(
            build_curve_rows(
                dataset=exp_name,
                method=method,
                scores=score_val,
                labels=labels_val,
                direction=direction,
                num_thresholds=curve_thresholds,
            )
        )

    return default_rows, matched_recall_rows, matched_reduction_rows, curve_rows, runtime_rows


def default_experiment_paths(root: Path) -> Dict[str, Path]:
    return {
        "MOT17_DPM": root / "realworld_smoke" / "MOT17_DPM",
        "MOT17_FRCNN": root / "realworld_smoke" / "MOT17_FRCNN",
        "MOT17_SDP": root / "realworld_smoke" / "MOT17_SDP",
        "MOT20": root / "realworld_mot20_smoke2" / "MOT20",
        "DanceTrack": root / "realworld_dance_smoke" / "DanceTrack",
        "KITTI": root / "realworld_kitti_smoke" / "KITTI",
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fair runtime + threshold sweep comparison for gating methods.")
    p.add_argument("--experiments-root", type=Path, default=Path("experiments"))
    p.add_argument("--out-dir", type=Path, default=Path("experiments/fair_analysis"))
    p.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of datasets to evaluate, e.g. MOT17_DPM MOT17_FRCNN MOT17_SDP MOT20 DanceTrack.",
    )
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--runtime-repeats", type=int, default=12)
    p.add_argument("--runtime-warmup", type=int, default=3)
    p.add_argument("--curve-thresholds", type=int, default=320)
    p.add_argument("--target-recall", type=float, default=0.97)
    p.add_argument("--target-reduction", type=float, default=0.745)
    return p.parse_args()


def write_tables(df: pd.DataFrame, out_csv: Path, out_md: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_md.write_text(format_report(df).to_markdown(index=False) + "\n", encoding="utf-8")


def macro_average(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "true_match_recall",
        "false_reject",
        "candidate_reduction",
        "precision",
        "f1",
        "avg_candidates_per_track",
        "runtime_s",
    ]
    return df.groupby("method")[metric_cols].mean().reset_index()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    exp_map = default_experiment_paths(args.experiments_root)
    if args.datasets:
        wanted = set(args.datasets)
        unknown = sorted(wanted - set(exp_map.keys()))
        if unknown:
            raise ValueError(f"Unknown dataset names in --datasets: {unknown}. Available: {sorted(exp_map.keys())}")
        exp_map = {k: v for k, v in exp_map.items() if k in wanted}
        if not exp_map:
            raise ValueError("No datasets selected after filtering.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_default: List[Dict[str, object]] = []
    all_matched_recall: List[Dict[str, object]] = []
    all_matched_reduction: List[Dict[str, object]] = []
    all_curves: List[Dict[str, object]] = []
    all_runtime: List[Dict[str, object]] = []

    for name, exp_dir in exp_map.items():
        print(f"[evaluate] {name}")
        default_rows, recall_rows, reduction_rows, curve_rows, runtime_rows = evaluate_dataset(
            exp_name=name,
            exp_dir=exp_dir,
            device=device,
            batch_size=args.batch_size,
            runtime_repeats=args.runtime_repeats,
            runtime_warmup=args.runtime_warmup,
            target_recall=args.target_recall,
            target_reduction=args.target_reduction,
            curve_thresholds=args.curve_thresholds,
        )
        all_default.extend(default_rows)
        all_matched_recall.extend(recall_rows)
        all_matched_reduction.extend(reduction_rows)
        all_curves.extend(curve_rows)
        all_runtime.extend(runtime_rows)

    default_df = pd.DataFrame(all_default)
    matched_recall_df = pd.DataFrame(all_matched_recall)
    matched_reduction_df = pd.DataFrame(all_matched_reduction)
    curves_df = pd.DataFrame(all_curves)
    runtime_df = pd.DataFrame(all_runtime)

    write_tables(
        df=default_df,
        out_csv=args.out_dir / "table_default.csv",
        out_md=args.out_dir / "table_default.md",
    )
    write_tables(
        df=matched_recall_df,
        out_csv=args.out_dir / "table_matched_recall.csv",
        out_md=args.out_dir / "table_matched_recall.md",
    )
    write_tables(
        df=matched_reduction_df,
        out_csv=args.out_dir / "table_matched_reduction.csv",
        out_md=args.out_dir / "table_matched_reduction.md",
    )
    write_tables(
        df=runtime_df,
        out_csv=args.out_dir / "runtime_audit.csv",
        out_md=args.out_dir / "runtime_audit.md",
    )
    (args.out_dir / "curves.csv").write_text(curves_df.to_csv(index=False), encoding="utf-8")

    macro_default = macro_average(default_df)
    macro_recall = macro_average(matched_recall_df)
    macro_reduction = macro_average(matched_reduction_df)
    macro_runtime = runtime_df.groupby("method")[
        [
            "runtime_inference_s",
            "runtime_end_to_end_s",
            "runtime_ms_per_pair",
            "runtime_ms_per_frame",
            "runtime_ms_per_sequence",
        ]
    ].mean().reset_index()

    macro_default.to_csv(args.out_dir / "macro_default.csv", index=False)
    macro_recall.to_csv(args.out_dir / "macro_matched_recall.csv", index=False)
    macro_reduction.to_csv(args.out_dir / "macro_matched_reduction.csv", index=False)
    macro_runtime.to_csv(args.out_dir / "macro_runtime.csv", index=False)

    summary = {
        "device": device.type,
        "target_recall": args.target_recall,
        "target_reduction": args.target_reduction,
        "paths": {
            "table_default": str(args.out_dir / "table_default.csv"),
            "table_matched_recall": str(args.out_dir / "table_matched_recall.csv"),
            "table_matched_reduction": str(args.out_dir / "table_matched_reduction.csv"),
            "runtime_audit": str(args.out_dir / "runtime_audit.csv"),
            "curves": str(args.out_dir / "curves.csv"),
            "macro_default": str(args.out_dir / "macro_default.csv"),
            "macro_runtime": str(args.out_dir / "macro_runtime.csv"),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
