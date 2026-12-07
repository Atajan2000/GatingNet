from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.data import PairBuildConfig, build_pairs_from_sequence_dirs
from gatingnet.eval import evaluate_from_files
from gatingnet.train import train_gatingnet


def split_sequence_dirs(seq_dirs: Iterable[Path], seed: int) -> Tuple[List[Path], List[Path]]:
    seq_dirs = [Path(s) for s in seq_dirs]
    if len(seq_dirs) < 2:
        raise ValueError("Need at least 2 sequences to split 50/50.")
    order = sorted(seq_dirs, key=lambda p: p.name)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(order))
    shuffled = [order[i] for i in perm]
    cut = len(shuffled) // 2
    cut = min(max(1, cut), len(shuffled) - 1)
    return sorted(shuffled[:cut], key=lambda p: p.name), sorted(shuffled[cut:], key=lambda p: p.name)


def list_mot17_by_detector(mot17_root: Path) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = defaultdict(list)
    for seq_dir in sorted(mot17_root.iterdir()):
        if not seq_dir.is_dir():
            continue
        if not ((seq_dir / "gt" / "gt.txt").exists() or (seq_dir / "gt.txt").exists()):
            continue
        name_parts = seq_dir.name.split("-")
        detector = name_parts[-1] if len(name_parts) >= 3 else "UNKNOWN"
        groups[detector].append(seq_dir)
    return dict(groups)


def list_seq_dirs(root: Path) -> List[Path]:
    seqs = []
    for seq_dir in sorted(root.iterdir()):
        if not seq_dir.is_dir():
            continue
        if (seq_dir / "gt" / "gt.txt").exists() or (seq_dir / "gt.txt").exists():
            seqs.append(seq_dir)
    return seqs


def parse_kitti_label_file(label_path: Path) -> List[List[float]]:
    rows = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        frame = int(parts[0]) + 1
        track_id = int(parts[1])
        cls_name = parts[2]
        if track_id < 0 or cls_name == "DontCare":
            continue
        x1 = float(parts[6])
        y1 = float(parts[7])
        x2 = float(parts[8])
        y2 = float(parts[9])
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        rows.append([frame, track_id, x1, y1, w, h, 1, 1, 1])
    return rows


def convert_kitti_to_mot(kitti_root: Path, out_root: Path) -> List[Path]:
    labels_dir = kitti_root / "labels"
    det_csv_path = kitti_root / "detections from yolo.csv"
    if not labels_dir.exists():
        raise FileNotFoundError(f"KITTI labels directory not found: {labels_dir}")
    if not det_csv_path.exists():
        raise FileNotFoundError(f"KITTI detection CSV not found: {det_csv_path}")

    out_root.mkdir(parents=True, exist_ok=True)
    det_df = pd.read_csv(det_csv_path)
    seq_dirs = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        seq_id = label_path.stem
        seq_name = f"KITTI-{seq_id}"
        seq_dir = out_root / seq_name
        (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
        (seq_dir / "det").mkdir(parents=True, exist_ok=True)

        gt_rows = parse_kitti_label_file(label_path)
        if not gt_rows:
            continue
        gt_df = pd.DataFrame(
            gt_rows, columns=["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]
        ).sort_values(["frame", "id"])
        gt_df.to_csv(seq_dir / "gt" / "gt.txt", header=False, index=False)

        seq_det = det_df[det_df["sequence"].astype(str).str.zfill(4) == seq_id].copy()
        det_rows = []
        det_counter = 1
        for row in seq_det.itertuples(index=False):
            frame = int(row.frame) + 1
            x1 = float(row.x1)
            y1 = float(row.y1)
            x2 = float(row.x2)
            y2 = float(row.y2)
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            conf = float(row.confidence)
            det_rows.append([frame, det_counter, x1, y1, w, h, conf, -1, -1, -1])
            det_counter += 1
        det_out = pd.DataFrame(det_rows) if det_rows else pd.DataFrame(columns=range(10))
        det_out.to_csv(seq_dir / "det" / "det.txt", header=False, index=False)

        max_frame = int(max(gt_df["frame"].max(), (det_out[0].max() if not det_out.empty else 1)))
        max_x = float(
            max(
                (gt_df["x"] + gt_df["w"]).max(),
                ((det_out[2] + det_out[4]).max() if not det_out.empty else 0.0),
            )
        )
        max_y = float(
            max(
                (gt_df["y"] + gt_df["h"]).max(),
                ((det_out[3] + det_out[5]).max() if not det_out.empty else 0.0),
            )
        )
        width = int(max(1242, np.ceil(max_x + 5)))
        height = int(max(375, np.ceil(max_y + 5)))
        seqinfo = (
            "[Sequence]\n"
            f"name={seq_name}\n"
            "imDir=image_02\n"
            "frameRate=10\n"
            f"seqLength={max_frame}\n"
            f"imWidth={width}\n"
            f"imHeight={height}\n"
            "imExt=.png\n"
        )
        (seq_dir / "seqinfo.ini").write_text(seqinfo, encoding="utf-8")
        seq_dirs.append(seq_dir)
    if not seq_dirs:
        raise RuntimeError("No valid KITTI sequences were converted.")
    return seq_dirs


def build_and_save_pairs(seq_dirs: List[Path], cfg: PairBuildConfig, out_csv: Path) -> pd.DataFrame:
    df = build_pairs_from_sequence_dirs(seq_dirs=seq_dirs, cfg=cfg)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[pairs] {out_csv} rows={len(df)} pos_ratio={float(df['label'].mean()):.4f}")
    return df


def run_experiment(
    exp_name: str,
    train_seq_dirs: List[Path],
    val_seq_dirs: List[Path],
    cfg: PairBuildConfig,
    out_root: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, float]:
    exp_dir = out_root / exp_name
    pair_train_csv = exp_dir / "pairs_train.csv"
    pair_val_csv = exp_dir / "pairs_val.csv"
    ckpt_path = exp_dir / "gatingnet.pt"
    metrics_path = exp_dir / "metrics.json"
    split_path = exp_dir / "split.json"

    exp_dir.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "train_sequences": [p.name for p in sorted(train_seq_dirs)],
        "val_sequences": [p.name for p in sorted(val_seq_dirs)],
    }
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    build_and_save_pairs(train_seq_dirs, cfg=cfg, out_csv=pair_train_csv)
    build_and_save_pairs(val_seq_dirs, cfg=cfg, out_csv=pair_val_csv)

    train_gatingnet(
        pair_csv=pair_train_csv,
        val_csv=pair_val_csv,
        output_ckpt=ckpt_path,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        val_ratio=0.5,
        seed=seed,
    )
    metrics = evaluate_from_files(pair_csv=pair_val_csv, ckpt_path=ckpt_path, out_json=metrics_path)
    print(f"[done] {exp_name} assoc_f1={metrics['assoc_f1']:.4f}")
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train/eval GatingNet across MOT17, MOT20, DanceTrack, KITTI.")
    p.add_argument("--datasets-root", type=Path, default=Path("datasets"))
    p.add_argument("--out-root", type=Path, default=Path("experiments/realworld"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--skip-kitti", action="store_true")
    p.add_argument("--skip-mot17", action="store_true")
    p.add_argument("--skip-mot20", action="store_true")
    p.add_argument("--skip-dancetrack", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    base_cfg = PairBuildConfig(
        neg_pos_ratio=3.0,
        max_neg_without_pos=128,
        max_pairs_per_frame=1800,
        max_candidates_per_track=80,
        pre_filter_maha_max=36.0,
        pre_filter_iou_min=0.0,
        frame_stride=1,
        hard_negative_ratio=0.75,
        min_hard_negatives=8,
        hard_neg_iou_min=0.03,
        hard_neg_maha_max=9.0,
        seed=args.seed,
    )

    results: Dict[str, Dict[str, float]] = {}

    if not args.skip_mot17:
        mot17_root = args.datasets_root / "MOT17"
        groups = list_mot17_by_detector(mot17_root)
        for detector in sorted(groups.keys()):
            seq_dirs = groups[detector]
            if len(seq_dirs) < 2:
                continue
            train_dirs, val_dirs = split_sequence_dirs(seq_dirs, seed=args.seed)
            exp_name = f"MOT17_{detector}"
            metrics = run_experiment(
                exp_name=exp_name,
                train_seq_dirs=train_dirs,
                val_seq_dirs=val_dirs,
                cfg=base_cfg,
                out_root=out_root,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
            )
            results[exp_name] = metrics

    if not args.skip_mot20:
        mot20_root = args.datasets_root / "MOT20"
        seq_dirs = list_seq_dirs(mot20_root)
        train_dirs, val_dirs = split_sequence_dirs(seq_dirs, seed=args.seed)
        exp_name = "MOT20"
        mot20_cfg = PairBuildConfig(
            **{
                **base_cfg.__dict__,
                "max_candidates_per_track": 64,
                "max_pairs_per_frame": 1400,
                "frame_stride": 3,
            }
        )
        metrics = run_experiment(
            exp_name=exp_name,
            train_seq_dirs=train_dirs,
            val_seq_dirs=val_dirs,
            cfg=mot20_cfg,
            out_root=out_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        results[exp_name] = metrics

    if not args.skip_dancetrack:
        dance_train_root = args.datasets_root / "DanceTrack" / "train"
        dance_val_root = args.datasets_root / "DanceTrack" / "val"
        train_dirs = list_seq_dirs(dance_train_root)
        val_dirs = list_seq_dirs(dance_val_root)
        dance_cfg = PairBuildConfig(
            **{
                **base_cfg.__dict__,
                "generate_det_if_missing": True,
                "synthetic_det_fp_rate": 2.5,
                "max_candidates_per_track": 64,
                "max_pairs_per_frame": 1400,
                "frame_stride": 2,
            }
        )
        exp_name = "DanceTrack"
        metrics = run_experiment(
            exp_name=exp_name,
            train_seq_dirs=train_dirs,
            val_seq_dirs=val_dirs,
            cfg=dance_cfg,
            out_root=out_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        results[exp_name] = metrics

    if not args.skip_kitti:
        kitti_root = args.datasets_root / "KITTI"
        kitti_mot_root = out_root / "_kitti_mot_cache"
        seq_dirs = convert_kitti_to_mot(kitti_root=kitti_root, out_root=kitti_mot_root)
        train_dirs, val_dirs = split_sequence_dirs(seq_dirs, seed=args.seed)
        exp_name = "KITTI"
        metrics = run_experiment(
            exp_name=exp_name,
            train_seq_dirs=train_dirs,
            val_seq_dirs=val_dirs,
            cfg=base_cfg,
            out_root=out_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        results[exp_name] = metrics

    summary_path = out_root / "summary_metrics.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
