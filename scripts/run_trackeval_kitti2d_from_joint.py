from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import trackeval


def tracker_tag(cfg: Dict[str, Any]) -> str:
    ub = "b1" if bool(cfg["use_byte"]) else "b0"
    s = f"tt{float(cfg['track_thresh']):.2f}_it{float(cfg['iou_thresh']):.2f}_in{float(cfg['inertia']):.2f}_dt{int(cfg['delta_t'])}_{ub}_{str(cfg['asso'])}"
    return s.replace("-", "n").replace("+", "p")


def gate_tag(cfg: Dict[str, Any]) -> str:
    rb = "rb1" if bool(cfg["rescue_best"]) else "rb0"
    s = f"m{str(cfg['mode'])}_th{float(cfg['threshold']):+.2f}_mw{float(cfg['margin_weight']):+.2f}_ri{float(cfg['rescue_iou']):.2f}_{rb}"
    return s.replace("+", "p").replace("-", "n")


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def kitti_line(frame0: int, tid: int, x: float, y: float, w: float, h: float, score: float) -> str:
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return (
        f"{frame0} {tid} Pedestrian 0 0 -1 "
        f"{x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f} "
        f"-1 -1 -1 -1000 -1000 -1000 -10 {score:.6f}"
    )


def convert_mot_to_kitti(src_txt: Path, dst_txt: Path) -> None:
    out = []
    for ln in src_txt.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 6:
            continue
        try:
            frame1 = int(float(parts[0]))
            tid = int(float(parts[1]))
            x = float(parts[2]); y = float(parts[3]); w = float(parts[4]); h = float(parts[5])
            score = float(parts[6]) if len(parts) > 6 else 1.0
        except ValueError:
            continue
        frame0 = max(0, frame1 - 1)
        out.append(kitti_line(frame0, tid, x, y, w, h, score))
    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    dst_txt.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")


def build_seqmap_and_gt(labels_dir: Path, gt_root: Path) -> list[str]:
    label_out = gt_root / "label_02"
    label_out.mkdir(parents=True, exist_ok=True)
    seq_rows = []
    seqs = []
    for lbl in sorted(labels_dir.glob("*.txt")):
        seq = lbl.stem
        seqs.append(seq)
        lines = [ln for ln in lbl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        (label_out / f"{seq}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        max_frame = 0
        for ln in lines:
            p = ln.split()
            if not p:
                continue
            try:
                fr = int(float(p[0]))
            except ValueError:
                continue
            max_frame = max(max_frame, fr)
        seq_len = max_frame + 1
        seq_rows.append((seq, 0, 0, seq_len))

    seqmap = gt_root / "evaluate_tracking.seqmap.training"
    with seqmap.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=' ')
        for row in seq_rows:
            w.writerow(row)
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser(description="Run official KITTI 2D Box TrackEval from joint summary outputs.")
    ap.add_argument("--joint-summary", type=Path, required=True)
    ap.add_argument("--kitti-labels", type=Path, default=Path("datasets/KITTI/labels"))
    ap.add_argument("--report-dir", type=Path, default=Path("reports/trackeval/KITTI_kitti2d"))
    args = ap.parse_args()

    obj = json.loads(args.joint_summary.read_text(encoding="utf-8"))
    best = obj["best"]
    ttag = tracker_tag(best["tracker"])
    gtag = gate_tag(best["gate"])

    tune_root = args.joint_summary.parent
    baseline_src = tune_root / "full" / "baseline" / ttag
    gating_src = tune_root / "full" / "gating" / ttag / gtag
    if not baseline_src.exists() or not gating_src.exists():
        raise FileNotFoundError("Could not locate baseline/gating dirs from joint summary best config.")

    gt_root = args.report_dir / "gt"
    seqs = build_seqmap_and_gt(args.kitti_labels, gt_root)

    trackers_root = args.report_dir / "trackers"
    for tracker_name, src_dir in [("baseline", baseline_src), ("gatingnet", gating_src)]:
        dst_data = trackers_root / tracker_name / "data"
        dst_data.mkdir(parents=True, exist_ok=True)
        for seq in seqs:
            src = src_dir / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"Missing MOT-format result file: {src}")
            convert_mot_to_kitti(src, dst_data / f"{seq}.txt")

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({
        "USE_PARALLEL": False,
        "PRINT_CONFIG": False,
        "TIME_PROGRESS": False,
        "DISPLAY_LESS_PROGRESS": True,
        "PLOT_CURVES": False,
        "OUTPUT_SUMMARY": True,
        "OUTPUT_DETAILED": True,
        "PRINT_RESULTS": True,
        "PRINT_ONLY_COMBINED": True,
    })

    dataset_config = trackeval.datasets.Kitti2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(gt_root),
        "TRACKERS_FOLDER": str(trackers_root),
        "OUTPUT_FOLDER": str(args.report_dir / "eval_output"),
        "TRACKERS_TO_EVAL": ["baseline", "gatingnet"],
        "TRACKER_DISPLAY_NAMES": ["baseline", "gatingnet"],
        "CLASSES_TO_EVAL": ["pedestrian"],
        "SPLIT_TO_EVAL": "training",
        "INPUT_AS_ZIP": False,
        "PRINT_CONFIG": False,
        "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_SUB_FOLDER": "",
    })

    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.Kitti2DBox(dataset_config)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    output_res, output_msg = evaluator.evaluate([dataset], metrics, show_progressbar=False)

    out_json = args.report_dir / "trackeval_full_metrics.json"
    out_json.write_text(json.dumps(to_jsonable({"output_res": output_res, "output_msg": output_msg}), indent=2), encoding="utf-8")
    print(json.dumps({
        "baseline_src": str(baseline_src),
        "gating_src": str(gating_src),
        "seq_count": len(seqs),
        "metrics_json": str(out_json),
    }, indent=2))


if __name__ == "__main__":
    main()
