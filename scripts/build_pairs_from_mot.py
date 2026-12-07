from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.data import PairBuildConfig, build_pairs_from_root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build association pairs from MOT-format data.")
    p.add_argument("--mot-root", type=Path, required=True, help="Root directory containing MOT sequences.")
    p.add_argument("--out-csv", type=Path, required=True, help="Output CSV path.")
    p.add_argument("--det-to-gt-iou", type=float, default=0.5, help="IoU threshold for det->GT labeling.")
    p.add_argument("--neg-pos-ratio", type=float, default=3.0, help="Negative/positive ratio per frame.")
    p.add_argument("--max-neg-without-pos", type=int, default=128, help="Max negatives for empty-positive frames.")
    p.add_argument("--max-pairs-per-frame", type=int, default=2000, help="Hard frame-level pair cap.")
    p.add_argument(
        "--max-candidates-per-track",
        type=int,
        default=80,
        help="Maximum candidate detections kept per track before frame-level sampling.",
    )
    p.add_argument(
        "--pre-filter-maha-max",
        type=float,
        default=36.0,
        help="Drop easy negatives farther than this Mahalanobis distance unless overlapping.",
    )
    p.add_argument(
        "--pre-filter-iou-min",
        type=float,
        default=0.0,
        help="Overlap fallback to keep negatives even when Mahalanobis is large.",
    )
    p.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Use every Nth frame for pair extraction (1 = all frames).",
    )
    p.add_argument(
        "--hard-negative-ratio",
        type=float,
        default=0.75,
        help="Fraction of sampled negatives reserved for hard negatives.",
    )
    p.add_argument(
        "--min-hard-negatives",
        type=int,
        default=8,
        help="Minimum hard negatives when negatives are sampled.",
    )
    p.add_argument(
        "--hard-neg-iou-min",
        type=float,
        default=0.03,
        help="Minimum predicted-box IoU to treat a negative as spatially close.",
    )
    p.add_argument(
        "--hard-neg-maha-max",
        type=float,
        default=9.0,
        help="Maximum Mahalanobis distance to treat a negative as spatially close.",
    )
    p.add_argument(
        "--generate-det-if-missing",
        action="store_true",
        help="Synthesize detections from GT when det files are absent (useful for DanceTrack).",
    )
    p.add_argument("--synthetic-det-recall", type=float, default=0.92)
    p.add_argument("--synthetic-det-fp-rate", type=float, default=2.0)
    p.add_argument("--synthetic-det-pos-noise", type=float, default=6.0)
    p.add_argument("--synthetic-det-size-noise", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PairBuildConfig(
        det_to_gt_iou=args.det_to_gt_iou,
        neg_pos_ratio=args.neg_pos_ratio,
        max_neg_without_pos=args.max_neg_without_pos,
        max_pairs_per_frame=args.max_pairs_per_frame,
        max_candidates_per_track=args.max_candidates_per_track,
        pre_filter_maha_max=args.pre_filter_maha_max,
        pre_filter_iou_min=args.pre_filter_iou_min,
        frame_stride=args.frame_stride,
        hard_negative_ratio=args.hard_negative_ratio,
        min_hard_negatives=args.min_hard_negatives,
        hard_neg_iou_min=args.hard_neg_iou_min,
        hard_neg_maha_max=args.hard_neg_maha_max,
        generate_det_if_missing=args.generate_det_if_missing,
        synthetic_det_recall=args.synthetic_det_recall,
        synthetic_det_fp_rate=args.synthetic_det_fp_rate,
        synthetic_det_pos_noise=args.synthetic_det_pos_noise,
        synthetic_det_size_noise=args.synthetic_det_size_noise,
        seed=args.seed,
    )
    df = build_pairs_from_root(args.mot_root, cfg=cfg)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(df)} pairs to {args.out_csv}")
    print(f"Positive ratio: {float(df['label'].mean()):.4f}")


if __name__ == "__main__":
    main()
