"""Evaluate saved ablation checkpoints without retraining."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from prepare_paper_pairs import DATASET_DIRS
from run_ablation_study import (
    AdaptiveGateMLP,
    FeatureScaler,
    KeepOnlyMLP,
    PairDataset,
    evaluate_model,
    macro,
)

VARIANTS = ("no_adaptive_ellipse", "no_hard_negative", "no_context", "keep_only")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=Path("experiments"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {key: [] for key in VARIANTS}
    labels = {}
    for name, run in DATASET_DIRS.items():
        val = pd.read_csv(args.experiments_root / run / "pairs_val.csv")
        for key in VARIANTS:
            path = args.checkpoint_root / key / name / "model.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            cols = ckpt["feature_columns"]
            variant = ckpt["variant"]
            if variant["key"] != key:
                raise ValueError(f"Unexpected checkpoint variant: {path}")
            labels[key] = variant["label"]
            if variant["kind"] == "keep_only":
                model = KeepOnlyMLP(input_dim=len(cols))
            else:
                model = AdaptiveGateMLP(input_dim=len(cols), gate_logit_scale=variant["gate_logit_scale"])
            model.load_state_dict(ckpt["model_state"])
            scaler = FeatureScaler(**{name: np.asarray(vals, dtype=np.float32)
                                      for name, vals in ckpt["scaler"].items()})
            ds = PairDataset(val, cols, scaler)
            loader = DataLoader(ds, batch_size=2048, shuffle=False)
            rows[key].append({"dataset": name, **evaluate_model(model.to(device), loader, device)})
    result = {labels[key]: {"macro": macro(group), "per_dataset": group} for key, group in rows.items()}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
