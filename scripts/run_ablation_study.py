from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.constants import FEATURE_COLUMNS, GEOM_COLUMNS, LABEL_COLUMN
from gatingnet.data import PairBuildConfig, build_pairs_from_sequence_dirs
from gatingnet.train import FeatureScaler, set_seed


CONTEXT_COLUMNS = {"track_age", "crowd_density", "camera_motion"}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    train_csv: Path
    val_csv: Path
    full_metrics_json: Path
    split_json: Path
    seq_root: Path
    train_subdir: str | None = None


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str
    kind: str
    feature_columns: Tuple[str, ...]
    train_source: str = "default"
    gate_logit_scale: float = 2.0
    lambda_geo: float = 0.5


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_columns: Iterable[str], scaler: FeatureScaler):
        self.feature_columns = list(feature_columns)
        x_raw = df[self.feature_columns].to_numpy(dtype=np.float32)
        self.x = scaler.transform(x_raw).astype(np.float32)
        self.geom = df[GEOM_COLUMNS].to_numpy(dtype=np.float32)
        self.y = df[LABEL_COLUMN].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.geom[idx], self.y[idx]


class AdaptiveGateMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        gate_logit_scale: float = 2.0,
        keep_temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.gate_logit_scale = gate_logit_scale
        self.keep_temperature = keep_temperature
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.radius_head = nn.Linear(hidden_dim, 1)
        self.ratio_head = nn.Linear(hidden_dim, 1)
        self.angle_head = nn.Linear(hidden_dim, 1)
        self.threshold_head = nn.Linear(hidden_dim, 1)
        self.score_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def elliptical_distance(
        dx: torch.Tensor,
        dy: torch.Tensor,
        cov_x: torch.Tensor,
        cov_y: torch.Tensor,
        radius: torch.Tensor,
        ratio: torch.Tensor,
        angle: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        sigma_x = torch.sqrt(torch.clamp(cov_x, min=eps))
        sigma_y = torch.sqrt(torch.clamp(cov_y, min=eps))
        major_axis = radius * ratio * sigma_x + eps
        minor_axis = radius / ratio * sigma_y + eps
        c = torch.cos(angle)
        s = torch.sin(angle)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        return torch.sqrt((u / major_axis) ** 2 + (v / minor_axis) ** 2 + eps)

    def forward(self, x: torch.Tensor, geom: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.backbone(x)
        radius = F.softplus(self.radius_head(h).squeeze(-1)) + 0.25
        ratio = torch.exp(torch.clamp(self.ratio_head(h).squeeze(-1), min=-1.2, max=1.2))
        angle = math.pi * torch.tanh(self.angle_head(h).squeeze(-1))
        threshold = torch.sigmoid(self.threshold_head(h).squeeze(-1))
        base_logit = self.score_head(h).squeeze(-1)
        dx = geom[:, 0]
        dy = geom[:, 1]
        cov_x = torch.clamp(geom[:, 2], min=1e-4)
        cov_y = torch.clamp(geom[:, 3], min=1e-4)
        distance = self.elliptical_distance(dx, dy, cov_x, cov_y, radius, ratio, angle)
        validity_logit = base_logit + self.gate_logit_scale * (1.0 - distance)
        validity = torch.sigmoid(validity_logit)
        keep_prob = torch.sigmoid((validity - threshold) / self.keep_temperature)
        return {
            "validity": validity,
            "threshold": threshold,
            "keep_prob": keep_prob,
            "elliptical_distance": distance,
        }


class KeepOnlyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, geom: torch.Tensor) -> Dict[str, torch.Tensor]:
        del geom
        keep_prob = torch.sigmoid(self.score_head(self.backbone(x)).squeeze(-1))
        return {
            "validity": keep_prob,
            "threshold": torch.full_like(keep_prob, 0.5),
            "keep_prob": keep_prob,
            "elliptical_distance": torch.ones_like(keep_prob),
        }


def weighted_focal_bce(prob: torch.Tensor, labels: torch.Tensor, pos_weight: float, gamma: float) -> torch.Tensor:
    eps = 1e-6
    p = torch.clamp(prob, min=eps, max=1.0 - eps)
    y = labels.float()
    loss_pos = -pos_weight * y * torch.pow(1.0 - p, gamma) * torch.log(p)
    loss_neg = -(1.0 - y) * torch.pow(p, gamma) * torch.log(1.0 - p)
    return (loss_pos + loss_neg).mean()


def loss_fn(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    kind: str,
    lambda_keep: float,
    lambda_geo: float,
    lambda_reg: float,
    lambda_fn: float,
    focal_gamma: float,
) -> torch.Tensor:
    labels = labels.float()
    if kind == "keep_only":
        keep_loss = weighted_focal_bce(outputs["keep_prob"], labels, pos_weight=3.0, gamma=focal_gamma)
        fn_soft = (labels * (1.0 - outputs["keep_prob"])).mean()
        return keep_loss + lambda_fn * fn_soft

    validity_loss = weighted_focal_bce(outputs["validity"], labels, pos_weight=2.0, gamma=focal_gamma)
    keep_loss = weighted_focal_bce(outputs["keep_prob"], labels, pos_weight=3.0, gamma=focal_gamma)
    d = outputs["elliptical_distance"]
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    geo_pos = (F.relu(d[pos_mask] - 1.0) ** 2).mean() if pos_mask.any() else torch.tensor(0.0, device=labels.device)
    geo_neg = (F.relu(1.0 - d[neg_mask]) ** 2).mean() if neg_mask.any() else torch.tensor(0.0, device=labels.device)
    geo_loss = geo_pos + 0.25 * geo_neg
    reg = ((outputs["threshold"] - 0.5) ** 2).mean()
    fn_soft = (labels * (1.0 - outputs["keep_prob"])).mean()
    return validity_loss + lambda_keep * keep_loss + lambda_geo * geo_loss + lambda_reg * reg + lambda_fn * fn_soft


def compute_metrics(keep: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    keep = keep.astype(bool)
    labels = labels.astype(bool)
    tp = float(np.sum(keep & labels))
    fp = float(np.sum(keep & (~labels)))
    fn = float(np.sum((~keep) & labels))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    reduction = 1.0 - float(np.mean(keep))
    return {
        "recall": recall,
        "false_reject": 1.0 - recall,
        "reduction": reduction,
        "precision": precision,
        "f1": f1,
    }


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_keep = []
    all_labels = []
    with torch.no_grad():
        for x, geom, y in loader:
            out = model(x.to(device), geom.to(device))
            keep = out["validity"] >= out["threshold"]
            all_keep.append(keep.cpu().numpy())
            all_labels.append(y.numpy())
    return compute_metrics(np.concatenate(all_keep), np.concatenate(all_labels))


def train_variant(
    train_csv: Path,
    val_csv: Path,
    variant: VariantSpec,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    min_delta: float,
    seed: int,
) -> Dict[str, float]:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    scaler = FeatureScaler.fit(train_df[list(variant.feature_columns)].to_numpy(dtype=np.float32))
    train_ds = PairDataset(train_df, variant.feature_columns, scaler=scaler)
    val_ds = PairDataset(val_df, variant.feature_columns, scaler=scaler)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if variant.kind == "keep_only":
        model: nn.Module = KeepOnlyMLP(input_dim=len(variant.feature_columns)).to(device)
    else:
        model = AdaptiveGateMLP(
            input_dim=len(variant.feature_columns),
            gate_logit_scale=variant.gate_logit_scale,
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_f1 = -1.0
    best_epoch = -1
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = []
        for x, geom, y in train_loader:
            x = x.to(device)
            geom = geom.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x, geom)
            loss = loss_fn(
                out,
                y,
                kind=variant.kind,
                lambda_keep=0.7,
                lambda_geo=variant.lambda_geo,
                lambda_reg=1e-3,
                lambda_fn=0.5,
                focal_gamma=1.5,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running.append(float(loss.item()))
        val_metrics = evaluate_model(model, val_loader, device=device)
        row = {"epoch": epoch, "train_loss": float(np.mean(running)), **val_metrics}
        history.append(row)
        print(
            f"[{variant.key}] epoch={epoch:03d} f1={val_metrics['f1']:.4f} "
            f"recall={val_metrics['recall']:.4f} reduction={val_metrics['reduction']:.4f}",
            flush=True,
        )
        if val_metrics["f1"] > best_f1 + min_delta:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate_model(model, val_loader, device=device)
    payload = {
        "variant": variant.label,
        "best_epoch": best_epoch,
        "feature_columns": list(variant.feature_columns),
        "metrics": metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    torch.save(
        {
            "model_state": best_state,
            "variant": variant.__dict__,
            "feature_columns": list(variant.feature_columns),
            "scaler": scaler.to_dict(),
            "best_epoch": best_epoch,
        },
        out_dir / "model.pt",
    )
    return payload


def dataset_specs(root: Path) -> Dict[str, DatasetSpec]:
    return {
        "MOT17-SDP": DatasetSpec(
            name="MOT17-SDP",
            train_csv=root / "experiments/realworld_smoke/MOT17_SDP/pairs_train.csv",
            val_csv=root / "experiments/realworld_smoke/MOT17_SDP/pairs_val.csv",
            full_metrics_json=root / "experiments/realworld_smoke/MOT17_SDP/metrics_long_earlystop.json",
            split_json=root / "experiments/realworld_smoke/MOT17_SDP/split.json",
            seq_root=root / "datasets/MOT17",
        ),
        "MOT20": DatasetSpec(
            name="MOT20",
            train_csv=root / "experiments/realworld_mot20_smoke2/MOT20/pairs_train.csv",
            val_csv=root / "experiments/realworld_mot20_smoke2/MOT20/pairs_val.csv",
            full_metrics_json=root / "experiments/realworld_mot20_smoke2/MOT20/metrics_long_earlystop.json",
            split_json=root / "experiments/realworld_mot20_smoke2/MOT20/split.json",
            seq_root=root / "datasets/MOT20",
        ),
        "DanceTrack": DatasetSpec(
            name="DanceTrack",
            train_csv=root / "experiments/realworld_dance_smoke/DanceTrack/pairs_train.csv",
            val_csv=root / "experiments/realworld_dance_smoke/DanceTrack/pairs_val.csv",
            full_metrics_json=root / "experiments/realworld_dance_smoke/DanceTrack/metrics_long_earlystop.json",
            split_json=root / "experiments/realworld_dance_smoke/DanceTrack/split.json",
            seq_root=root / "datasets/DanceTrack/train",
        ),
        "KITTI": DatasetSpec(
            name="KITTI",
            train_csv=root / "experiments/realworld_kitti_smoke/KITTI/pairs_train.csv",
            val_csv=root / "experiments/realworld_kitti_smoke/KITTI/pairs_val.csv",
            full_metrics_json=root / "experiments/realworld_kitti_smoke/KITTI/metrics_long_earlystop.json",
            split_json=root / "experiments/realworld_kitti_smoke/KITTI/split.json",
            seq_root=root / "experiments/realworld_kitti_smoke/_kitti_mot_cache",
        ),
    }


def no_hard_config(dataset_name: str, seed: int) -> PairBuildConfig:
    kwargs = dict(
        neg_pos_ratio=3.0,
        max_neg_without_pos=128,
        max_pairs_per_frame=1800,
        max_candidates_per_track=80,
        pre_filter_maha_max=36.0,
        pre_filter_iou_min=0.0,
        frame_stride=1,
        hard_negative_ratio=0.0,
        min_hard_negatives=0,
        hard_neg_iou_min=0.03,
        hard_neg_maha_max=9.0,
        seed=seed,
    )
    if dataset_name == "MOT20":
        kwargs.update(max_candidates_per_track=64, max_pairs_per_frame=1400, frame_stride=3)
    elif dataset_name == "DanceTrack":
        kwargs.update(
            generate_det_if_missing=True,
            synthetic_det_fp_rate=2.5,
            max_candidates_per_track=64,
            max_pairs_per_frame=1400,
            frame_stride=2,
        )
    return PairBuildConfig(**kwargs)


def build_no_hard_train(spec: DatasetSpec, out_csv: Path, seed: int) -> Path:
    if out_csv.exists():
        return out_csv
    split = json.loads(spec.split_json.read_text(encoding="utf-8"))
    train_names = split["train_sequences"]
    seq_dirs = [spec.seq_root / name for name in train_names]
    missing = [str(p) for p in seq_dirs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing sequence dirs for {spec.name}: {missing[:5]}")
    cfg = no_hard_config(spec.name, seed=seed)
    df = build_pairs_from_sequence_dirs(seq_dirs=seq_dirs, cfg=cfg)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[no-hard pairs] {spec.name}: rows={len(df)} pos={float(df[LABEL_COLUMN].mean()):.4f}", flush=True)
    return out_csv


def load_full_metrics(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "recall": data["candidate_recall"],
        "false_reject": 1.0 - data["candidate_recall"],
        "reduction": data["candidate_reduction"],
        "precision": data["candidate_precision"],
        "f1": data["candidate_f1"],
    }


def macro(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["recall", "false_reject", "reduction", "precision", "f1"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GatingNet association-level ablation study.")
    p.add_argument("--input-root", type=Path, default=ROOT, help="Root containing datasets/ and experiments/.")
    p.add_argument("--out-root", type=Path, default=Path("experiments/ablation_study"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--datasets", nargs="*", default=["MOT17-SDP", "MOT20", "DanceTrack", "KITTI"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    specs = dataset_specs(args.input_root)
    all_features = tuple(FEATURE_COLUMNS)
    no_context = tuple(c for c in FEATURE_COLUMNS if c not in CONTEXT_COLUMNS)
    variants = [
        VariantSpec("no_adaptive_ellipse", "w/o adaptive ellipse", "adaptive", all_features, gate_logit_scale=0.0, lambda_geo=0.0),
        VariantSpec("no_hard_negative", "w/o hard-negative mining", "adaptive", all_features, train_source="no_hard"),
        VariantSpec("no_context", "w/o context features", "adaptive", no_context),
        VariantSpec("keep_only", "MLP keep-only", "keep_only", all_features, gate_logit_scale=0.0, lambda_geo=0.0),
    ]

    per_dataset_rows = []
    by_variant: Dict[str, List[Dict[str, float]]] = {"Full GatingNet": []}

    for dataset_name in args.datasets:
        spec = specs[dataset_name]
        full_metrics = load_full_metrics(spec.full_metrics_json)
        by_variant["Full GatingNet"].append(full_metrics)
        per_dataset_rows.append({"dataset": dataset_name, "variant": "Full GatingNet", **full_metrics})
        for variant in variants:
            print(f"[run] dataset={dataset_name} variant={variant.label}", flush=True)
            train_csv = spec.train_csv
            if variant.train_source == "no_hard":
                train_csv = build_no_hard_train(
                    spec,
                    args.out_root / "no_hard_pairs" / dataset_name / "pairs_train.csv",
                    seed=args.seed,
                )
            result = train_variant(
                train_csv=train_csv,
                val_csv=spec.val_csv,
                variant=variant,
                out_dir=args.out_root / variant.key / dataset_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                min_delta=args.min_delta,
                seed=args.seed,
            )
            metrics = result["metrics"]
            by_variant.setdefault(variant.label, []).append(metrics)
            per_dataset_rows.append({"dataset": dataset_name, "variant": variant.label, **metrics})

    macro_rows = []
    for variant_label, rows in by_variant.items():
        macro_rows.append({"variant": variant_label, **macro(rows)})

    per_dataset_df = pd.DataFrame(per_dataset_rows)
    macro_df = pd.DataFrame(macro_rows)
    pct_cols = ["recall", "false_reject", "reduction", "precision", "f1"]
    per_dataset_pct = per_dataset_df.copy()
    macro_pct = macro_df.copy()
    per_dataset_pct[pct_cols] = per_dataset_pct[pct_cols] * 100.0
    macro_pct[pct_cols] = macro_pct[pct_cols] * 100.0

    per_dataset_df.to_csv(args.out_root / "ablation_per_dataset.csv", index=False)
    macro_df.to_csv(args.out_root / "ablation_macro.csv", index=False)
    per_dataset_pct.to_csv(args.out_root / "ablation_per_dataset_percent.csv", index=False)
    macro_pct.to_csv(args.out_root / "ablation_macro_percent.csv", index=False)
    (args.out_root / "ablation_summary.json").write_text(
        json.dumps({"macro": macro_rows, "per_dataset": per_dataset_rows}, indent=2),
        encoding="utf-8",
    )
    print("[macro percent]")
    print(macro_pct.to_string(index=False))
    print(f"[done] wrote results to {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
