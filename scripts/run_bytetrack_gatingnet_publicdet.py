from __future__ import annotations

import argparse
import configparser
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Dict, Iterable, List, Tuple

import motmetrics as mm
import numpy as np
import pandas as pd

if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

ROOT = Path(__file__).resolve().parents[1]
BYTETRACK_ROOT = ROOT / "ByteTrack-main"
sys.path.insert(0, str(BYTETRACK_ROOT))

from yolox.tracker.basetrack import BaseTrack  # noqa: E402
from yolox.tracker.byte_tracker import BYTETracker  # noqa: E402


TRAIN_SEQS = ["MOT17-02-SDP", "MOT17-11-SDP", "MOT17-13-SDP"]
VAL_SEQS = ["MOT17-04-SDP", "MOT17-05-SDP", "MOT17-09-SDP", "MOT17-10-SDP"]


def parse_seqinfo(seq_dir: Path) -> Dict[str, int]:
    cp = configparser.ConfigParser()
    cp.read(seq_dir / "seqinfo.ini")
    sec = cp["Sequence"]
    return {
        "frame_rate": int(float(sec.get("frameRate", 30))),
        "seq_length": int(float(sec.get("seqLength", 0))),
        "width": int(float(sec.get("imWidth", 1920))),
        "height": int(float(sec.get("imHeight", 1080))),
    }


def read_det(det_file: Path) -> pd.DataFrame:
    df = pd.read_csv(det_file, header=None)
    if df.shape[1] < 7:
        for i in range(df.shape[1], 7):
            df[i] = 1.0
    df = df.iloc[:, :7].copy()
    df.columns = ["frame", "id", "x", "y", "w", "h", "score"]
    df["frame"] = df["frame"].astype(int)
    df[["x", "y", "w", "h", "score"]] = df[["x", "y", "w", "h", "score"]].astype(float)
    if (df["score"] <= 0).all():
        df["score"] = 1.0
    return df


def write_results(path: Path, results: List[Tuple[int, int, np.ndarray, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for frame_id, track_id, tlwh, score in results:
            f.write(
                f"{frame_id},{track_id},{tlwh[0]:.2f},{tlwh[1]:.2f},"
                f"{tlwh[2]:.2f},{tlwh[3]:.2f},{score:.4f},-1,-1,-1\n"
            )


def read_mot_results(filename: Path, is_gt: bool = False, is_ignore: bool = False) -> Dict[int, list]:
    valid_labels = {1}
    ignore_labels = {2, 7, 8, 12}
    results: Dict[int, list] = {}
    if not filename.exists():
        return results
    with filename.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            frame = int(float(parts[0]))
            if frame < 1:
                continue
            x, y, w, h = [float(v) for v in parts[2:6]]
            target_id = int(float(parts[1]))
            if is_gt:
                if len(parts) >= 8:
                    mark = int(float(parts[6]))
                    label = int(float(parts[7]))
                    if mark == 0 or label not in valid_labels:
                        continue
                score = 1.0
            elif is_ignore:
                if len(parts) >= 9:
                    label = int(float(parts[7]))
                    vis = float(parts[8])
                    if label not in ignore_labels and vis >= 0:
                        continue
                else:
                    continue
                score = 1.0
            else:
                score = float(parts[6])
            results.setdefault(frame, []).append(((x, y, w, h), target_id, score))
    return results


def unzip_objs(objs: list) -> tuple[np.ndarray, list, list]:
    if len(objs) > 0:
        tlwhs, ids, scores = zip(*objs)
    else:
        tlwhs, ids, scores = [], [], []
    return np.asarray(tlwhs, dtype=float).reshape(-1, 4), list(ids), list(scores)


def run_sequence(seq_dir: Path, out_file: Path, args: argparse.Namespace) -> None:
    info = parse_seqinfo(seq_dir)
    det_df = read_det(seq_dir / "det" / "det.txt")
    det_by_frame = {int(k): v for k, v in det_df.groupby("frame")}

    BaseTrack._count = 0
    tracker_args = SimpleNamespace(
        track_thresh=args.track_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.match_thresh,
        mot20=False,
        gatingnet_ckpt=str(args.gatingnet_ckpt) if args.gatingnet_ckpt else None,
        gatingnet_mode=args.gatingnet_mode,
        gatingnet_weight=args.gatingnet_weight,
        gatingnet_keep_threshold=args.gatingnet_keep_threshold,
        gatingnet_hard_reject_threshold=args.gatingnet_hard_reject_threshold,
        gatingnet_score_source=args.gatingnet_score_source,
        gatingnet_device=args.gatingnet_device,
    )
    tracker = BYTETracker(tracker_args, frame_rate=info["frame_rate"])
    results: List[Tuple[int, int, np.ndarray, float]] = []

    for frame_id in range(1, info["seq_length"] + 1):
        frame_det = det_by_frame.get(frame_id)
        if frame_det is None or len(frame_det) == 0:
            output = np.zeros((0, 5), dtype=np.float32)
        else:
            xywh = frame_det[["x", "y", "w", "h"]].to_numpy(dtype=np.float32)
            scores = frame_det["score"].to_numpy(dtype=np.float32)
            tlbr = xywh.copy()
            tlbr[:, 2] = xywh[:, 0] + xywh[:, 2]
            tlbr[:, 3] = xywh[:, 1] + xywh[:, 3]
            output = np.concatenate([tlbr, scores[:, None]], axis=1).astype(np.float32)

        online_targets = tracker.update(
            output,
            img_info=(info["height"], info["width"]),
            img_size=(info["height"], info["width"]),
        )
        for target in online_targets:
            tlwh = target.tlwh
            vertical = tlwh[2] / max(1e-6, tlwh[3]) > args.aspect_ratio_thresh
            if tlwh[2] * tlwh[3] <= args.min_box_area or vertical:
                continue
            results.append((frame_id, int(target.track_id), tlwh.copy(), float(target.score)))

    write_results(out_file, results)


def eval_mot_results(data_root: Path, seqs: Iterable[str], result_dir: Path) -> pd.DataFrame:
    try:
        mm.lap.default_solver = "scipy"
    except Exception:
        pass

    accs = []
    names = []
    for seq in seqs:
        gt_frame_dict = read_mot_results(data_root / seq / "gt" / "gt.txt", is_gt=True)
        gt_ignore_frame_dict = read_mot_results(data_root / seq / "gt" / "gt.txt", is_ignore=True)
        result_frame_dict = read_mot_results(result_dir / f"{seq}.txt", is_gt=False)
        acc = mm.MOTAccumulator(auto_id=True)
        frames = sorted(set(gt_frame_dict.keys()) | set(result_frame_dict.keys()))
        for frame_id in frames:
            trk_objs = result_frame_dict.get(frame_id, [])
            trk_tlwhs, trk_ids = unzip_objs(trk_objs)[:2]
            gt_objs = gt_frame_dict.get(frame_id, [])
            gt_tlwhs, gt_ids = unzip_objs(gt_objs)[:2]
            ignore_objs = gt_ignore_frame_dict.get(frame_id, [])
            ignore_tlwhs = unzip_objs(ignore_objs)[0]

            keep = np.ones(len(trk_tlwhs), dtype=bool)
            ignore_dist = mm.distances.iou_matrix(ignore_tlwhs, trk_tlwhs, max_iou=0.5)
            if len(ignore_dist) > 0:
                match_is, match_js = mm.lap.linear_sum_assignment(ignore_dist)
                match_is = np.asarray(match_is, dtype=int)
                match_js = np.asarray(match_js, dtype=int)
                match_ious = ignore_dist[match_is, match_js]
                match_js = match_js[np.logical_not(np.isnan(match_ious))]
                keep[match_js] = False
                trk_tlwhs = trk_tlwhs[keep]
                trk_ids = np.asarray(trk_ids)[keep].tolist()

            distances = mm.distances.iou_matrix(gt_tlwhs, trk_tlwhs, max_iou=0.5)
            acc.update(gt_ids, trk_ids, distances)
        accs.append(acc)
        names.append(seq)

    metrics = [
        "mota",
        "idf1",
        "idp",
        "idr",
        "num_switches",
        "num_fragmentations",
        "precision",
        "recall",
        "num_false_positives",
        "num_misses",
    ]
    mh = mm.metrics.create()
    return mh.compute_many(accs, metrics=metrics, names=names, generate_overall=True)


def write_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "motmetrics_summary.csv")
    report = summary.copy()
    for col in ["mota", "idf1", "idp", "idr", "precision", "recall"]:
        report[col] = report[col].map(lambda x: f"{100.0 * float(x):.2f}")
    for col in ["num_switches", "num_fragmentations", "num_false_positives", "num_misses"]:
        report[col] = report[col].map(lambda x: f"{float(x):.0f}")
    (out_dir / "motmetrics_summary.md").write_text(report.to_markdown() + "\n", encoding="utf-8")
    (out_dir / "motmetrics_overall.json").write_text(
        json.dumps(summary.loc["OVERALL"].to_dict(), indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Run ByteTrack with optional GatingNet on MOT17-SDP public detections.")
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "MOT17")
    p.add_argument("--split", choices=["train", "val", "all"], default="val")
    p.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "bytetrack_gatingnet_mot17_sdp")
    p.add_argument("--gatingnet-ckpt", type=Path, default=ROOT / "experiments" / "realworld_smoke" / "MOT17_SDP" / "gatingnet.pt")
    p.add_argument("--gatingnet-mode", choices=["none", "mask", "fuse", "hybrid", "boost"], default="fuse")
    p.add_argument("--gatingnet-weight", type=float, default=0.25)
    p.add_argument("--gatingnet-keep-threshold", type=float, default=0.5)
    p.add_argument("--gatingnet-hard-reject-threshold", type=float, default=0.0)
    p.add_argument("--gatingnet-score-source", choices=["keep_prob", "validity", "margin"], default="keep_prob")
    p.add_argument("--gatingnet-device", default="cpu")
    p.add_argument("--track-thresh", type=float, default=0.5)
    p.add_argument("--match-thresh", type=float, default=0.8)
    p.add_argument("--track-buffer", type=int, default=30)
    p.add_argument("--min-box-area", type=float, default=10.0)
    p.add_argument("--aspect-ratio-thresh", type=float, default=1.6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.gatingnet_mode == "none":
        args.gatingnet_ckpt = None
    if args.split == "train":
        seqs = TRAIN_SEQS
    elif args.split == "val":
        seqs = VAL_SEQS
    else:
        seqs = TRAIN_SEQS + VAL_SEQS

    result_dir = args.out_dir / "data"
    result_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["seqs"] = seqs
    config["gatingnet_ckpt"] = str(args.gatingnet_ckpt) if args.gatingnet_ckpt else None
    config["data_root"] = str(args.data_root)
    config["out_dir"] = str(args.out_dir)
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for seq in seqs:
        print(f"[track] {seq}")
        run_sequence(args.data_root / seq, result_dir / f"{seq}.txt", args)

    summary = eval_mot_results(args.data_root, seqs, result_dir)
    write_summary(summary, args.out_dir)
    print(summary)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
