"""Replay the selected OC-SORT settings without repeating the parameter search."""

import argparse
import json
from pathlib import Path

from tune_ocsort_joint import GateCfg, TrackerCfg, run_tracker

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("DanceTrack", "KITTI"), required=True)
    parser.add_argument("--seq-root", type=Path, required=True)
    parser.add_argument("--gatingnet-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.gatingnet_ckpt.is_file():
        raise FileNotFoundError(args.gatingnet_ckpt)

    cfg = json.loads((ROOT / "configs" / "paper" / f"ocsort-{args.dataset}.json").read_text())
    tracker = TrackerCfg(**cfg["tracker"])
    gate = GateCfg(**cfg["gate"])
    seqs = sorted(p for p in args.seq_root.iterdir() if (p / "det" / "det.txt").is_file())
    if len(seqs) != {"DanceTrack": 25, "KITTI": 21}[args.dataset]:
        raise ValueError(f"Unexpected {args.dataset} sequence count: {len(seqs)}")

    full = args.out_dir / "full"
    options = (args.gatingnet_ckpt, args.device, 0)
    baseline = run_tracker(seqs, full / "baseline" / tracker.tag(), tracker, None, *options)
    gatingnet = run_tracker(seqs, full / "gating" / tracker.tag() / gate.tag(), tracker, gate, *options)
    summary = {"best": {**cfg, "baseline": baseline, "gating": gatingnet}, "sequence_count": len(seqs)}
    (args.out_dir / "joint_tune_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
