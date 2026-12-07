"""Build the association-pair inputs using the recorded sequence splits."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from run_realworld_benchmark import (
    PairBuildConfig,
    build_and_save_pairs,
    convert_kitti_to_mot,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIRS = {
    "MOT17-SDP": "realworld_smoke/MOT17_SDP",
    "MOT20": "realworld_mot20_smoke2/MOT20",
    "DanceTrack": "realworld_dance_smoke/DanceTrack",
    "KITTI": "realworld_kitti_smoke/KITTI",
}


def prepare(dataset: str, data_root: Path, experiments_root: Path) -> None:
    dest = experiments_root / DATASET_DIRS[dataset]
    split = json.loads((ROOT / "configs" / "paper" / f"{dataset}.json").read_text())
    cfg = PairBuildConfig(max_pairs_per_frame=1800, seed=7)
    if dataset == "MOT20":
        cfg = replace(cfg, max_candidates_per_track=64, max_pairs_per_frame=1400, frame_stride=3)
    if dataset == "DanceTrack":
        cfg = replace(
            cfg, generate_det_if_missing=True, synthetic_det_fp_rate=2.5,
            max_candidates_per_track=64, max_pairs_per_frame=1400, frame_stride=2,
        )
    if dataset == "KITTI":
        seq_root = dest.parent / "_kitti_mot_cache"
        convert_kitti_to_mot(data_root / "KITTI", seq_root)
    else:
        seq_root = data_root / ("MOT17" if dataset == "MOT17-SDP" else dataset)

    for stage in ("train", "val"):
        names = split[f"{stage}_sequences"]
        stage_root = seq_root / stage if dataset == "DanceTrack" else seq_root
        dirs = [stage_root / name for name in names]
        for seq in dirs:
            if not (seq / "gt" / "gt.txt").is_file():
                raise FileNotFoundError(seq / "gt" / "gt.txt")
            if dataset != "DanceTrack" and not (seq / "det" / "det.txt").is_file():
                raise FileNotFoundError(seq / "det" / "det.txt")
        build_and_save_pairs(dirs, cfg, dest / f"pairs_{stage}.csv")
    (dest / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--experiments-root", type=Path, default=ROOT / "experiments")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_DIRS, default=list(DATASET_DIRS))
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, args.datasets_root, args.experiments_root)


if __name__ == "__main__":
    main()
