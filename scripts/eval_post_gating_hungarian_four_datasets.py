from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_association_compare_gates_mot_dance import (  # noqa: E402
    binary_metrics,
    evaluate_assignment_with_scores,
    keep_from_scores,
    tune_methods,
)
from gatingnet.constants import LABEL_COLUMN  # noqa: E402
from gatingnet.eval import run_inference  # noqa: E402


DATASETS: Dict[str, Path] = {
    "MOT17-SDP": ROOT / "experiments" / "realworld_smoke" / "MOT17_SDP",
    "MOT20": ROOT / "experiments" / "realworld_mot20_smoke2" / "MOT20",
    "DanceTrack": ROOT / "experiments" / "realworld_dance_smoke" / "DanceTrack",
    "KITTI": ROOT / "experiments" / "realworld_kitti_smoke" / "KITTI",
}


def fmt_pct(x: float) -> str:
    return f"{100.0 * float(x):.2f}"


def evaluate_dataset(dataset: str, exp_dir: Path, batch_size: int) -> List[Dict[str, object]]:
    train_csv = exp_dir / "pairs_train.csv"
    val_csv = exp_dir / "pairs_val.csv"
    ckpt = exp_dir / "gatingnet.pt"
    if not train_csv.exists() or not val_csv.exists() or not ckpt.exists():
        raise FileNotFoundError(f"Missing train/val pairs or checkpoint for {dataset}: {exp_dir}")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    labels = val_df[LABEL_COLUMN].to_numpy(dtype="int32")
    tuned = tune_methods(train_df)

    iou = val_df["iou_pred"].to_numpy(dtype="float32")
    maha = val_df["maha_dist"].to_numpy(dtype="float32")
    motion = ((val_df["motion_cos"].to_numpy(dtype="float32") + 1.0) * 0.5).clip(0.0, 1.0)
    dist_penalty = (maha.clip(min=0.0) ** 0.5)
    dist_penalty = dist_penalty / (1.0 + dist_penalty)

    score_map = {
        "IoU Gate": (iou, float(tuned["IoU Gate"]["thr"]), "high"),
        "Mahalanobis": (maha, float(tuned["Mahalanobis"]["thr"]), "low"),
        "DIoU": (
            iou - float(tuned["DIoU"]["alpha"]) * dist_penalty,
            float(tuned["DIoU"]["thr"]),
            "high",
        ),
        "IoU+Motion": (
            float(tuned["IoU+Motion"]["w_iou"]) * iou
            + (1.0 - float(tuned["IoU+Motion"]["w_iou"])) * motion,
            float(tuned["IoU+Motion"]["thr"]),
            "high",
        ),
    }

    rows: List[Dict[str, object]] = []
    for method, (score, threshold, direction) in score_map.items():
        keep = keep_from_scores(score, threshold, direction)
        cand = binary_metrics(labels, keep)
        assoc = evaluate_assignment_with_scores(val_df, keep, score, direction)
        rows.append({"Dataset": dataset, "Method": method, **cand, **assoc})

    enriched = run_inference(val_df, ckpt_path=ckpt, batch_size=batch_size)
    g_keep = enriched["keep"].to_numpy(dtype=bool)
    g_score = enriched["validity"].to_numpy(dtype="float32")
    cand = binary_metrics(labels, g_keep)
    assoc = evaluate_assignment_with_scores(val_df, g_keep, g_score, "high")
    rows.append({"Dataset": dataset, "Method": "GatingNet", **cand, **assoc})
    return rows


def main() -> None:
    out_dir = ROOT / "experiments" / "post_gating_hungarian_4datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for dataset, exp_dir in DATASETS.items():
        print(f"[eval] {dataset}")
        rows.extend(evaluate_dataset(dataset, exp_dir, batch_size=4096))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "post_gating_hungarian.csv", index=False)
    (out_dir / "post_gating_hungarian.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )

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
    macro.to_csv(out_dir / "post_gating_hungarian_macro.csv", index=False)

    report = df.copy()
    macro_report = macro.copy()
    pct_cols = [
        "candidate_precision",
        "candidate_recall",
        "candidate_f1",
        "candidate_reduction",
        "assoc_precision",
        "assoc_recall",
        "assoc_f1",
    ]
    for col in pct_cols:
        report[col] = report[col].map(fmt_pct)
        macro_report[col] = macro_report[col].map(fmt_pct)
    (out_dir / "post_gating_hungarian.md").write_text(
        report.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    (out_dir / "post_gating_hungarian_macro.md").write_text(
        macro_report.to_markdown(index=False) + "\n", encoding="utf-8"
    )

    summary = {
        "datasets": list(DATASETS.keys()),
        "winner_by_assoc_f1_macro": macro.iloc[0]["Method"],
        "winner_assoc_f1_macro": float(macro.iloc[0]["assoc_f1"]),
        "paths": {
            "per_dataset_csv": str(out_dir / "post_gating_hungarian.csv"),
            "per_dataset_md": str(out_dir / "post_gating_hungarian.md"),
            "macro_csv": str(out_dir / "post_gating_hungarian_macro.csv"),
            "macro_md": str(out_dir / "post_gating_hungarian_macro.md"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
