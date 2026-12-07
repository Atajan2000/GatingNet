from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "src"))

from yolox.tracker import matching  # noqa: E402
from yolox.tracker.basetrack import BaseTrack, TrackState  # noqa: E402
from yolox.tracker.byte_tracker import (  # noqa: E402
    BYTETracker,
    STrack,
    joint_stracks,
    remove_duplicate_stracks,
    sub_stracks,
)
from yolox.tracker.gatingnet_adapter import GatingNetByteAdapter  # noqa: E402

from run_bytetrack_gatingnet_publicdet import (  # noqa: E402
    TRAIN_SEQS,
    VAL_SEQS,
    eval_mot_results,
    parse_seqinfo,
    read_det,
    write_summary,
)


class SingleStageGatingTracker(BYTETracker):
    """ByteTrack state management with one GatingNet-scored Hungarian association."""

    def __init__(self, args: argparse.Namespace, frame_rate: int = 30) -> None:
        super().__init__(args, frame_rate=frame_rate)
        ckpt = getattr(args, "gatingnet_ckpt", None)
        self.single_stage_adapter = None
        if ckpt:
            self.single_stage_adapter = GatingNetByteAdapter(
                ckpt_path=ckpt,
                mode="none",
                score_source=getattr(args, "gatingnet_score_source", "validity"),
                device=getattr(args, "gatingnet_device", "cpu"),
            )

    def _association_cost(self, tracks: List[STrack], detections: List[STrack], img_h: int, img_w: int) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=float)
        if self.single_stage_adapter is None or self.args.single_cost_mode == "iou":
            dists = matching.iou_distance(tracks, detections)
            if not self.args.mot20:
                dists = matching.fuse_score(dists, detections)
            return dists

        image_area = float(max(1, img_h) * max(1, img_w))
        scores = self.single_stage_adapter.score_matrix(tracks, detections, image_area)
        gnet_cost = 1.0 - scores
        if self.args.single_cost_mode == "gatingnet":
            return gnet_cost
        if self.args.single_cost_mode == "fuse":
            dists = matching.iou_distance(tracks, detections)
            if not self.args.mot20:
                dists = matching.fuse_score(dists, detections)
            return (1.0 - self.args.gatingnet_weight) * dists + self.args.gatingnet_weight * gnet_cost
        if self.args.single_cost_mode == "boost":
            dists = matching.iou_distance(tracks, detections)
            if not self.args.mot20:
                dists = matching.fuse_score(dists, detections)
            return np.clip(dists - self.args.gatingnet_weight * scores, 0.0, None)
        raise ValueError(f"Unknown single_cost_mode: {self.args.single_cost_mode}")

    def update(self, output_results: np.ndarray, img_info: Tuple[int, int], img_size: Tuple[int, int]) -> List[STrack]:
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if output_results.shape[1] == 5:
            scores = output_results[:, 4]
            bboxes = output_results[:, :4]
        else:
            output_results = output_results.cpu().numpy()
            scores = output_results[:, 4] * output_results[:, 5]
            bboxes = output_results[:, :4]

        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        bboxes = bboxes.copy() / scale

        keep_inds = scores > self.args.det_low_thresh
        dets = bboxes[keep_inds]
        scores_keep = scores[keep_inds]
        detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for (tlbr, s) in zip(dets, scores_keep)]

        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        strack_pool = joint_stracks(joint_stracks(tracked_stracks, self.lost_stracks), unconfirmed)
        unconfirmed_obj_ids = {id(track) for track in unconfirmed}
        STrack.multi_predict(strack_pool)
        dists = self._association_cost(strack_pool, detections, img_h, img_w)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.single_match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = strack_pool[it]
            if id(track) in unconfirmed_obj_ids:
                track.mark_removed()
                removed_stracks.append(track)
            elif track.state == TrackState.Tracked:
                track.mark_lost()
                lost_stracks.append(track)

        for inew in u_detection:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)

        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        return [track for track in self.tracked_stracks if track.is_activated]


def write_results(path: Path, results: List[Tuple[int, int, np.ndarray, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for frame_id, track_id, tlwh, score in results:
            f.write(
                f"{frame_id},{track_id},{tlwh[0]:.2f},{tlwh[1]:.2f},"
                f"{tlwh[2]:.2f},{tlwh[3]:.2f},{score:.4f},-1,-1,-1\n"
            )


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
        det_low_thresh=args.det_low_thresh,
        single_match_thresh=args.single_match_thresh,
        single_cost_mode=args.single_cost_mode,
        gatingnet_ckpt=str(args.gatingnet_ckpt) if args.gatingnet_ckpt else None,
        gatingnet_weight=args.gatingnet_weight,
        gatingnet_score_source=args.gatingnet_score_source,
        gatingnet_device=args.gatingnet_device,
    )
    tracker = SingleStageGatingTracker(tracker_args, frame_rate=info["frame_rate"])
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Run single-stage GatingNet+Hungarian association on MOT17-SDP public detections.")
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "MOT17")
    p.add_argument("--split", choices=["train", "val", "all"], default="val")
    p.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "bytetrack_single_stage_gatingnet")
    p.add_argument("--gatingnet-ckpt", type=Path, default=None)
    p.add_argument("--single-cost-mode", choices=["gatingnet", "fuse", "boost", "iou"], default="gatingnet")
    p.add_argument("--gatingnet-weight", type=float, default=0.1)
    p.add_argument("--gatingnet-score-source", choices=["keep_prob", "validity", "margin"], default="validity")
    p.add_argument("--gatingnet-device", default="cpu")
    p.add_argument("--single-match-thresh", type=float, default=0.5)
    p.add_argument("--track-thresh", type=float, default=0.5)
    p.add_argument("--det-low-thresh", type=float, default=0.1)
    p.add_argument("--match-thresh", type=float, default=0.8)
    p.add_argument("--track-buffer", type=int, default=30)
    p.add_argument("--min-box-area", type=float, default=10.0)
    p.add_argument("--aspect-ratio-thresh", type=float, default=1.6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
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
        print(f"[track-single] {seq}")
        run_sequence(args.data_root / seq, result_dir / f"{seq}.txt", args)

    summary = eval_mot_results(args.data_root, seqs, result_dir)
    write_summary(summary, args.out_dir)
    print(summary)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
