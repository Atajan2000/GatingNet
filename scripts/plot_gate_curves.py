from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot gating sweep curves from compare_gates.py output.")
    p.add_argument("--curves-csv", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="Optional dataset subset to plot.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.curves_csv)
    if args.datasets:
        df = df[df["dataset"].isin(set(args.datasets))].copy()
        if df.empty:
            raise ValueError("No rows left after --datasets filtering.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for dataset, ds_df in df.groupby("dataset"):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
        ax_pr = axes[0, 0]
        ax_rr = axes[0, 1]
        ax_fr = axes[1, 0]
        ax_f1 = axes[1, 1]

        for method, mdf in ds_df.groupby("method"):
            mdf = mdf.sort_values("threshold")
            ax_pr.plot(mdf["true_match_recall"], mdf["precision"], label=method, linewidth=1.8)
            ax_rr.plot(mdf["candidate_reduction"], mdf["true_match_recall"], label=method, linewidth=1.8)
            ax_fr.plot(mdf["candidate_reduction"], mdf["false_reject"], label=method, linewidth=1.8)
            ax_f1.plot(mdf["threshold"], mdf["f1"], label=method, linewidth=1.8)

        ax_pr.set_title("Precision vs Recall")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.grid(alpha=0.25)

        ax_rr.set_title("Recall vs Candidate Reduction")
        ax_rr.set_xlabel("Candidate Reduction")
        ax_rr.set_ylabel("Recall")
        ax_rr.grid(alpha=0.25)

        ax_fr.set_title("False Reject vs Candidate Reduction")
        ax_fr.set_xlabel("Candidate Reduction")
        ax_fr.set_ylabel("False Reject")
        ax_fr.grid(alpha=0.25)

        ax_f1.set_title("F1 vs Threshold")
        ax_f1.set_xlabel("Threshold")
        ax_f1.set_ylabel("F1")
        ax_f1.grid(alpha=0.25)

        handles, labels = ax_pr.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        fig.suptitle(f"Gating Tradeoff Curves - {dataset}", y=0.99)
        fig.tight_layout()

        out_png = args.out_dir / f"{dataset}_curves.png"
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
