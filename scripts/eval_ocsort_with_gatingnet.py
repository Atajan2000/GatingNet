from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Compatibility for motmetrics on NumPy >= 2.0.
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)  # type: ignore[attr-defined]

import motmetrics as mm

ROOT = Path(__file__).resolve().parents[1]
OCSORT_ROOT = ROOT / "OC_SORT-master"
if str(OCSORT_ROOT) not in sys.path:
    sys.path.insert(0, str(OCSORT_ROOT))

from trackers.ocsort_tracker.ocsort import OCSort  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Evaluate OC-SORT baseline vs GatingNet-gated OC-SORT using public MOT detections.")
    p.add_argument("--seq-root", type=Path, required=True, help="Root containing MOT sequence folders.")
    p.add_argument("--seq-pattern", type=str, default="*", help="Glob pattern for sequence folders.")
    p.add_argument("--gatingnet-ckpt", type=Path, required=True, help="Path to trained GatingNet checkpoint.")
    p.add_argument("--out-dir", type=Path, default=Path("experiments/ocsort_gatingnet_eval"))
    p.add_argument("--track-thresh", type=float, default=0.6)
    p.add_argument("--iou-thresh", type=float, default=0.3)
    p.add_argument("--delta-t", type=int, default=3)
    p.add_argument("--inertia", type=float, default=0.2)
    p.add_argument("--asso", type=str, default="iou")
    p.add_argument("--gatingnet-device", type=str, default="cpu")
    p.add_argument("--gatingnet-threshold", type=float, default=0.0)
    p.add_argument("--gatingnet-margin-weight", type=float, default=0.0)
    p.add_argument("--gatingnet-mode", type=str, default="hybrid", choices=["hard", "soft", "hybrid"])
    p.add_argument("--gatingnet-rescue-iou", type=float, default=0.3)
    p.add_argument("--gatingnet-rescue-best", action="store_true")
    p.add_argument("--no-gatingnet-rescue-best", dest="gatingnet_rescue_best", action="store_false")
    p.set_defaults(gatingnet_rescue_best=True)
    p.add_argument("--max-seqs", type=int, default=0, help="0 means all.")
    p.add_argument("--max-frames", type=int, default=0, help="0 means all.")
    return p.parse_args()


def read_seq_hw(seq_dir: Path) -> Tuple[int, int]:
    seqinfo = seq_dir / "seqinfo.ini"
    if not seqinfo.exists():
        return 1080, 1920
    h = None
    w = None
    for line in seqinfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("imHeight="):
            h = int(float(line.split("=", 1)[1]))
        elif line.startswith("imWidth="):
            w = int(float(line.split("=", 1)[1]))
    if h is None or w is None:
        return 1080, 1920
    return h, w


def run_tracker_on_sequence(
    seq_dir: Path,
    tracker: OCSort,
    out_txt: Path,
    max_frames: int = 0,
) -> None:
    det_path = seq_dir / "det" / "det.txt"
    if not det_path.exists():
        det_path = seq_dir / "det.txt"
    if not det_path.exists():
        raise FileNotFoundError(f"Missing detection file: {det_path}")
    rows = []
    text = det_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p for p in line.split(",") if p != ""] if "," in line else line.split()
        if len(parts) < 6:
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue
        # MOT det format may have 7 or 10 columns; we keep needed fields.
        frame = int(vals[0])
        det_id = int(vals[1]) if len(vals) > 1 else -1
        x = float(vals[2]) if len(vals) > 2 else 0.0
        y = float(vals[3]) if len(vals) > 3 else 0.0
        w = float(vals[4]) if len(vals) > 4 else 0.0
        h = float(vals[5]) if len(vals) > 5 else 0.0
        conf = float(vals[6]) if len(vals) > 6 else 1.0
        rows.append([frame, det_id, x, y, w, h, conf])

    det = pd.DataFrame(rows, columns=["frame", "det_id", "x", "y", "w", "h", "conf"])
    if det.empty:
        out_txt.write_text("", encoding="utf-8")
        return
    det["frame"] = det["frame"].astype(int)
    if (det["conf"] <= 0.0).all():
        det["conf"] = 1.0

    h, w = read_seq_hw(seq_dir)
    frames = sorted(det["frame"].unique().tolist())
    if max_frames > 0:
        frames = frames[:max_frames]

    lines: List[str] = []
    for frame in frames:
        fr = det[det["frame"] == frame]
        if len(fr) == 0:
            output = np.empty((0, 5), dtype=np.float32)
        else:
            x1 = fr["x"].to_numpy(np.float32)
            y1 = fr["y"].to_numpy(np.float32)
            x2 = x1 + fr["w"].to_numpy(np.float32)
            y2 = y1 + fr["h"].to_numpy(np.float32)
            s = fr["conf"].to_numpy(np.float32)
            output = np.stack([x1, y1, x2, y2, s], axis=1)

        tracks = tracker.update(output, img_info=(h, w), img_size=(h, w))
        if tracks is None or len(tracks) == 0:
            continue
        for t in tracks:
            x1, y1, x2, y2, tid = float(t[0]), float(t[1]), float(t[2]), float(t[3]), int(t[4])
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            lines.append(f"{frame},{tid},{x1:.3f},{y1:.3f},{bw:.3f},{bh:.3f},1,-1,-1,-1\n")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("".join(lines), encoding="utf-8")


def evaluate_run(seq_dirs: List[Path], result_dir: Path) -> Dict[str, float]:
    accs = []
    names = []
    for seq_dir in seq_dirs:
        gt_path = seq_dir / "gt" / "gt.txt"
        if not gt_path.exists():
            gt_path = seq_dir / "gt.txt"
        pred_path = result_dir / f"{seq_dir.name}.txt"
        if not gt_path.exists() or not pred_path.exists():
            continue
        gt = mm.io.loadtxt(str(gt_path), fmt="mot15-2D", min_confidence=1)
        ts = mm.io.loadtxt(str(pred_path), fmt="mot15-2D", min_confidence=-1)
        acc = mm.utils.compare_to_groundtruth(gt, ts, "iou", distth=0.5)
        accs.append(acc)
        names.append(seq_dir.name)

    mh = mm.metrics.create()
    metrics = [
        "idf1",
        "mota",
        "precision",
        "recall",
        "num_switches",
        "num_misses",
        "num_false_positives",
        "num_fragmentations",
        "num_objects",
    ]
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    overall = summary.loc["OVERALL"].to_dict() if "OVERALL" in summary.index else {}
    return {k: float(v) for k, v in overall.items()}


def main() -> None:
    args = parse_args()
    seq_dirs = sorted([p for p in args.seq_root.glob(args.seq_pattern) if p.is_dir()])
    if args.max_seqs > 0:
        seq_dirs = seq_dirs[: args.max_seqs]
    if not seq_dirs:
        raise FileNotFoundError(f"No sequence directories matched: root={args.seq_root}, pattern={args.seq_pattern}")

    baseline_dir = args.out_dir / "baseline"
    gating_dir = args.out_dir / "gatingnet"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    gating_dir.mkdir(parents=True, exist_ok=True)

    # Baseline run
    for seq_dir in seq_dirs:
        trk = OCSort(
            det_thresh=args.track_thresh,
            iou_threshold=args.iou_thresh,
            delta_t=args.delta_t,
            asso_func=args.asso,
            inertia=args.inertia,
        )
        run_tracker_on_sequence(seq_dir, trk, baseline_dir / f"{seq_dir.name}.txt", max_frames=args.max_frames)

    # GatingNet run
    for seq_dir in seq_dirs:
        trk = OCSort(
            det_thresh=args.track_thresh,
            iou_threshold=args.iou_thresh,
            delta_t=args.delta_t,
            asso_func=args.asso,
            inertia=args.inertia,
            use_gatingnet=True,
            gatingnet_ckpt=str(args.gatingnet_ckpt),
            gatingnet_device=args.gatingnet_device,
            gatingnet_threshold=args.gatingnet_threshold,
            gatingnet_margin_weight=args.gatingnet_margin_weight,
            gatingnet_mode=args.gatingnet_mode,
            gatingnet_rescue_iou=args.gatingnet_rescue_iou,
            gatingnet_rescue_best=args.gatingnet_rescue_best,
        )
        run_tracker_on_sequence(seq_dir, trk, gating_dir / f"{seq_dir.name}.txt", max_frames=args.max_frames)

    base_metrics = evaluate_run(seq_dirs, baseline_dir)
    gate_metrics = evaluate_run(seq_dirs, gating_dir)

    report = {
        "seq_root": str(args.seq_root),
        "seq_pattern": args.seq_pattern,
        "num_sequences": len(seq_dirs),
        "max_frames": args.max_frames,
        "baseline": base_metrics,
        "gatingnet": gate_metrics,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
