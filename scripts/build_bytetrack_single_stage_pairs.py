from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BYTETRACK_ROOT = ROOT / "ByteTrack-main"
sys.path.insert(0, str(BYTETRACK_ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from gatingnet.constants import LABEL_COLUMN, META_COLUMNS, FEATURE_COLUMNS  # noqa: E402
from yolox.tracker import matching  # noqa: E402
from yolox.tracker.basetrack import BaseTrack, TrackState  # noqa: E402
from yolox.tracker.byte_tracker import (  # noqa: E402
    BYTETracker,
    STrack,
    joint_stracks,
    remove_duplicate_stracks,
    sub_stracks,
)

from build_bytetrack_runtime_pairs import (  # noqa: E402
    TRAIN_SEQS,
    VAL_SEQS,
    balance_pairs,
    det_gt_ids_for_frame,
    feature_rows,
    make_detection_tracks,
    parse_seqinfo,
    read_det,
    read_gt,
)


class SingleStagePairCollector(BYTETracker):
    """Collects candidate pairs from one all-detection Hungarian association step."""

    def __init__(self, args: argparse.Namespace, frame_rate: int, seq_name: str, image_area: float) -> None:
        super().__init__(args, frame_rate=frame_rate)
        self.seq_name = seq_name
        self.image_area = image_area
        self.rows: List[dict] = []

    @staticmethod
    def _preserve_track_gt(track: object, det: object) -> None:
        det_gt = int(getattr(det, "det_gt_id", -1))
        old_gt = int(getattr(track, "gt_id", -1))
        if old_gt < 0 and det_gt >= 0:
            track.gt_id = det_gt
        track.last_det_gt_id = det_gt

    @staticmethod
    def _activate_with_gt(track: object, kalman_filter: object, frame_id: int) -> None:
        track.gt_id = int(getattr(track, "det_gt_id", -1))
        track.activate(kalman_filter, frame_id)

    def update_with_labels(
        self,
        output_results: np.ndarray,
        det_gt_ids: np.ndarray,
        det_indices: np.ndarray,
        img_info: Tuple[int, int],
        img_size: Tuple[int, int],
    ) -> List[STrack]:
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
        gt_keep = det_gt_ids[keep_inds]
        idx_keep = det_indices[keep_inds]
        detections = make_detection_tracks(dets, scores_keep, gt_keep, idx_keep) if len(dets) > 0 else []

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
        self.rows.extend(
            feature_rows(
                seq=self.seq_name,
                frame=self.frame_id,
                stage="single",
                tracks=strack_pool,
                detections=detections,
                image_area=self.image_area,
            )
        )

        dists = matching.iou_distance(strack_pool, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            self._preserve_track_gt(track, det)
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

        unmatched_detections = [detections[i] for i in u_detection]
        for det in unmatched_detections:
            if det.score < self.det_thresh:
                continue
            self._activate_with_gt(det, self.kalman_filter, self.frame_id)
            activated_stracks.append(det)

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


def build_sequence_pairs(seq_dir: Path, args: argparse.Namespace) -> pd.DataFrame:
    info = parse_seqinfo(seq_dir)
    det_df = read_det(seq_dir / "det" / "det.txt")
    gt_df = read_gt(seq_dir / "gt" / "gt.txt")
    det_by_frame = {int(k): v.reset_index(drop=True) for k, v in det_df.groupby("frame")}
    gt_by_frame = {
        int(frame): [(int(r.id), np.asarray([r.x, r.y, r.w, r.h], dtype=np.float32)) for r in frame_df.itertuples()]
        for frame, frame_df in gt_df.groupby("frame")
    }

    BaseTrack._count = 0
    tracker_args = argparse.Namespace(
        track_thresh=args.track_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.collection_match_thresh,
        det_low_thresh=args.det_low_thresh,
        mot20=False,
        gatingnet_ckpt=None,
    )
    tracker = SingleStagePairCollector(
        tracker_args,
        frame_rate=info["frame_rate"],
        seq_name=seq_dir.name,
        image_area=float(max(1, info["height"]) * max(1, info["width"])),
    )

    for frame_id in range(1, info["seq_length"] + 1):
        frame_det = det_by_frame.get(frame_id)
        if frame_det is None or len(frame_det) == 0:
            output = np.zeros((0, 5), dtype=np.float32)
            gt_ids = np.zeros(0, dtype=np.int32)
            det_indices = np.zeros(0, dtype=np.int32)
        else:
            xywh = frame_det[["x", "y", "w", "h"]].to_numpy(dtype=np.float32)
            scores = frame_det["score"].to_numpy(dtype=np.float32)
            gt_ids = det_gt_ids_for_frame(xywh, gt_by_frame.get(frame_id, []), iou_thr=args.det_gt_iou)
            det_indices = np.arange(len(frame_det), dtype=np.int32)
            tlbr = xywh.copy()
            tlbr[:, 2] = xywh[:, 0] + xywh[:, 2]
            tlbr[:, 3] = xywh[:, 1] + xywh[:, 3]
            output = np.concatenate([tlbr, scores[:, None]], axis=1).astype(np.float32)

        tracker.update_with_labels(
            output,
            det_gt_ids=gt_ids,
            det_indices=det_indices,
            img_info=(info["height"], info["width"]),
            img_size=(info["height"], info["width"]),
        )

    if not tracker.rows:
        return pd.DataFrame(columns=META_COLUMNS + ["stage", "track_gt_id", "det_gt_id"] + FEATURE_COLUMNS + [LABEL_COLUMN])
    return pd.DataFrame(tracker.rows)


def build_split(seqs: Sequence[str], args: argparse.Namespace) -> pd.DataFrame:
    parts = []
    for seq in seqs:
        print(f"[collect-single] {seq}", flush=True)
        seq_df = build_sequence_pairs(args.data_root / seq, args)
        pos = int(seq_df[LABEL_COLUMN].sum()) if not seq_df.empty else 0
        print(f"  raw_pairs={len(seq_df)} positives={pos}", flush=True)
        parts.append(seq_df)
    raw_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if args.raw_csv is not None:
        args.raw_csv.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(args.raw_csv, index=False)
    return balance_pairs(raw_df, args)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build GatingNet pairs from single-stage ByteTrack association matrices.")
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "MOT17")
    p.add_argument("--split", choices=["train", "val", "all"], default="train")
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--raw-csv", type=Path, default=None)
    p.add_argument("--det-gt-iou", type=float, default=0.5)
    p.add_argument("--track-thresh", type=float, default=0.5)
    p.add_argument("--det-low-thresh", type=float, default=0.1)
    p.add_argument("--collection-match-thresh", type=float, default=0.8)
    p.add_argument("--track-buffer", type=int, default=30)
    p.add_argument("--neg-pos-ratio", type=float, default=6.0)
    p.add_argument("--max-neg-without-pos", type=int, default=32)
    p.add_argument("--hard-negative-ratio", type=float, default=0.75)
    p.add_argument("--max-total-pairs", type=int, default=1200000)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.split == "train":
        seqs = TRAIN_SEQS
    elif args.split == "val":
        seqs = VAL_SEQS
    else:
        seqs = TRAIN_SEQS + VAL_SEQS
    out_df = build_split(seqs, args)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    summary = {
        "split": args.split,
        "seqs": list(seqs),
        "rows": int(len(out_df)),
        "positives": int(out_df[LABEL_COLUMN].sum()) if not out_df.empty else 0,
        "positive_ratio": float(out_df[LABEL_COLUMN].mean()) if not out_df.empty else 0.0,
        "out_csv": str(args.out_csv),
        "raw_csv": str(args.raw_csv) if args.raw_csv is not None else None,
    }
    (args.out_csv.parent / f"{args.out_csv.stem}_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
