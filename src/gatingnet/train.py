"""Training utilities for GatingNet."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .constants import FEATURE_COLUMNS, GEOM_COLUMNS, LABEL_COLUMN
from .model import GatingNet, gatingnet_loss


@dataclass
class FeatureScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray) -> "FeatureScaler":
        mean = data.mean(axis=0).astype(np.float32)
        std = data.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean) / self.std

    def to_dict(self) -> Dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, scaler: FeatureScaler):
        x_raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        self.x = scaler.transform(x_raw).astype(np.float32)
        self.geom = df[GEOM_COLUMNS].to_numpy(dtype=np.float32)
        self.y = df[LABEL_COLUMN].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.geom[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_val(df: pd.DataFrame, val_ratio: float = 0.2, seed: int = 7) -> Tuple[pd.DataFrame, pd.DataFrame]:
    seqs = sorted(df["seq"].unique().tolist())
    if len(seqs) >= 3:
        rng = np.random.default_rng(seed)
        rng.shuffle(seqs)
        val_count = max(1, int(round(len(seqs) * val_ratio)))
        val_set = set(seqs[:val_count])
        train_df = df[~df["seq"].isin(val_set)].reset_index(drop=True)
        val_df = df[df["seq"].isin(val_set)].reset_index(drop=True)
        return train_df, val_df

    # Fallback: temporal split per sequence.
    train_parts = []
    val_parts = []
    for _, seq_df in df.groupby("seq"):
        frames = sorted(seq_df["frame"].unique().tolist())
        cut = frames[max(1, int(round((1.0 - val_ratio) * len(frames)))) - 1]
        train_parts.append(seq_df[seq_df["frame"] <= cut])
        val_parts.append(seq_df[seq_df["frame"] > cut])
    train_df = pd.concat(train_parts, axis=0, ignore_index=True)
    val_df = pd.concat(val_parts, axis=0, ignore_index=True)
    if len(val_df) == 0:
        val_df = train_df.sample(frac=min(0.2, val_ratio), random_state=seed)
        train_df = train_df.drop(val_df.index).reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
    return train_df, val_df


def _safe_div(n: float, d: float) -> float:
    return float(n / d) if d > 0 else 0.0


def compute_binary_metrics(pred_keep: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    pred_keep = pred_keep.astype(bool)
    labels = labels.astype(bool)
    tp = float(np.sum(pred_keep & labels))
    fp = float(np.sum(pred_keep & (~labels)))
    fn = float(np.sum((~pred_keep) & labels))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    reduction = 1.0 - float(np.mean(pred_keep))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "candidate_reduction": reduction,
    }


def evaluate_epoch(
    model: GatingNet,
    loader: DataLoader,
    device: torch.device,
    loss_kwargs: Dict[str, float] | None = None,
) -> Dict[str, float]:
    model.eval()
    losses = []
    all_keep = []
    all_labels = []
    loss_kwargs = loss_kwargs or {}
    with torch.no_grad():
        for x, geom, y in loader:
            x = x.to(device)
            geom = geom.to(device)
            y = y.to(device)
            out = model(x, geom)
            loss_dict = gatingnet_loss(out, y, **loss_kwargs)
            losses.append(float(loss_dict["total"].item()))
            keep = out["validity"] >= out["threshold"]
            all_keep.append(keep.cpu().numpy())
            all_labels.append(y.cpu().numpy())
    keep_np = np.concatenate(all_keep, axis=0) if all_keep else np.zeros(0, dtype=bool)
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.zeros(0, dtype=np.float32)
    metrics = compute_binary_metrics(keep_np, labels_np)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def train_gatingnet(
    pair_csv: Path,
    output_ckpt: Path,
    val_csv: Path | None = None,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    val_ratio: float = 0.2,
    seed: int = 7,
    early_stop_patience: int = 8,
    early_stop_min_delta: float = 1e-4,
    lambda_keep: float = 0.7,
    lambda_geo: float = 0.5,
    lambda_reg: float = 1e-3,
    pos_weight_validity: float = 2.0,
    pos_weight_keep: float = 3.0,
    focal_gamma: float = 1.5,
    lambda_fn: float = 0.5,
) -> Dict[str, float]:
    set_seed(seed)
    train_df = pd.read_csv(pair_csv)
    required = set(FEATURE_COLUMNS + GEOM_COLUMNS + [LABEL_COLUMN, "seq", "frame"])
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"Missing columns in {pair_csv}: {sorted(missing)}")

    if val_csv is not None:
        val_df = pd.read_csv(val_csv)
        missing_val = required - set(val_df.columns)
        if missing_val:
            raise ValueError(f"Missing columns in {val_csv}: {sorted(missing_val)}")
    else:
        train_df, val_df = split_train_val(train_df, val_ratio=val_ratio, seed=seed)
    scaler = FeatureScaler.fit(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    train_ds = PairDataset(train_df, scaler=scaler)
    val_ds = PairDataset(val_df, scaler=scaler)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatingNet(input_dim=len(FEATURE_COLUMNS), hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_kwargs = {
        "lambda_keep": lambda_keep,
        "lambda_geo": lambda_geo,
        "lambda_reg": lambda_reg,
        "pos_weight_validity": pos_weight_validity,
        "pos_weight_keep": pos_weight_keep,
        "focal_gamma": focal_gamma,
        "lambda_fn": lambda_fn,
    }

    best_state = None
    best_f1 = -1.0
    best_epoch = -1
    stale_epochs = 0
    stopped_early = False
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
            loss_dict = gatingnet_loss(out, y, **loss_kwargs)
            loss_dict["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running.append(float(loss_dict["total"].item()))

        val_metrics = evaluate_epoch(model, val_loader, device=device, loss_kwargs=loss_kwargs)
        train_loss = float(np.mean(running)) if running else 0.0
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)
        print(
            f"[epoch {epoch:03d}] train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_recall={val_metrics['recall']:.4f} reduction={val_metrics['candidate_reduction']:.4f}"
        )
        if val_metrics["f1"] > (best_f1 + early_stop_min_delta):
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if early_stop_patience > 0 and stale_epochs >= early_stop_patience:
                stopped_early = True
                print(
                    f"[early-stop] no val_f1 improvement > {early_stop_min_delta} "
                    f"for {early_stop_patience} epochs; stopping at epoch {epoch}."
                )
                break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": best_state,
        "feature_columns": FEATURE_COLUMNS,
        "geom_columns": GEOM_COLUMNS,
        "scaler": scaler.to_dict(),
        "model_hparams": {
            "input_dim": len(FEATURE_COLUMNS),
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "gate_logit_scale": 2.0,
            "keep_temperature": 0.1,
        },
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "val_source": str(val_csv) if val_csv is not None else "internal_split",
        "early_stop_patience": early_stop_patience,
        "early_stop_min_delta": early_stop_min_delta,
        "stopped_early": stopped_early,
        "loss_config": loss_kwargs,
        "history": history,
    }
    torch.save(payload, output_ckpt)
    summary = {
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "checkpoint": str(output_ckpt),
        "stopped_early": stopped_early,
    }
    print(json.dumps(summary, indent=2))
    return summary
