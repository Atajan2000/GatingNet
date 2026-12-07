from __future__ import annotations

import argparse
import configparser
import json
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BYTETRACK_ROOT = ROOT / "ByteTrack-main"
sys.path.insert(0, str(BYTETRACK_ROOT))
sys.path.insert(0, str(ROOT / "src"))

from gatingnet.constants import FEATURE_COLUMNS, LABEL_COLUMN, META_COLUMNS  # noqa: E402
from yolox.tracker import matching  # noqa: E402
from yolox.tracker.basetrack import BaseTrack, TrackState  # noqa: E402
from yolox.tracker.byte_tracker import (  # noqa: E402
    BYTETracker,
    STrack,
    joint_stracks,
    remove_duplicate_stracks,
    sub_stracks,
)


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
    df.columns = ["frame", "det_id", "x", "y", "w", "h", "score"]
    df["frame"] = df["frame"].astype(int)
    df["det_id"] = df["det_id"].astype(int)
    df[["x", "y", "w", "h", "score"]] = df[["x", "y", "w", "h", "score"]].astype(float)
    if (df["score"] <= 0.0).all():
        df["score"] = 1.0
    return df.reset_index(drop=True)


def read_gt(gt_file: Path) -> pd.DataFrame:
    df = pd.read_csv(gt_file, header=None)
    if df.shape[1] < 9:
        for i in range(df.shape[1], 9):
            df[i] = 0.0
    df = df.iloc[:, :9].copy()
    df.columns = ["frame", "id", "x", "y", "w", "h", "mark", "cls", "vis"]
    df["frame"] = df["frame"].astype(int)
    df["id"] = df["id"].astype(int)
    df[["x", "y", "w", "h", "mark", "cls", "vis"]] = df[
        ["x", "y", "w", "h", "mark", "cls", "vis"]
    ].astype(float)
    return df[(df["mark"] > 0.0) & (df["cls"] == 1)].reset_index(drop=True)


def xywh_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = [float(v) for v in a]
    bx1, by1, bw, bh = [float(v) for v in b]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return float(inter / union) if union > 0.0 else 0.0


def center_xywh(box: np.ndarray) -> np.ndarray:
    return np.asarray([box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]], dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = float(np.linalg.norm(a))
    bn = float(np.linalg.norm(b))
    if an <= 1e-6 or bn <= 1e-6:
        return 0.0
    return float(np.dot(a, b) / (an * bn))


def det_gt_ids_for_frame(det_xywh: np.ndarray, gt_items: Sequence[Tuple[int, np.ndarray]], iou_thr: float) -> np.ndarray:
    out = np.full(len(det_xywh), -1, dtype=np.int32)
    if len(det_xywh) == 0 or len(gt_items) == 0:
        return out

    candidates: List[Tuple[float, int, int, int]] = []
    for det_idx, det_box in enumerate(det_xywh):
        for gt_idx, (gt_id, gt_box) in enumerate(gt_items):
            iou = xywh_iou(det_box, gt_box)
            if iou >= iou_thr:
                candidates.append((iou, det_idx, gt_idx, gt_id))
    candidates.sort(key=lambda x: x[0], reverse=True)

    used_det = set()
    used_gt = set()
    for _, det_idx, gt_idx, gt_id in candidates:
        if det_idx in used_det or gt_idx in used_gt:
            continue
        used_det.add(det_idx)
        used_gt.add(gt_idx)
        out[det_idx] = int(gt_id)
    return out


def make_detection_tracks(tlbrs: np.ndarray, scores: np.ndarray, gt_ids: np.ndarray, det_indices: np.ndarray) -> List[STrack]:
    detections = []
    for tlbr, score, gt_id, det_index in zip(tlbrs, scores, gt_ids, det_indices):
        det = STrack(STrack.tlbr_to_tlwh(tlbr), float(score))
        det.det_gt_id = int(gt_id)
        det.det_index = int(det_index)
        detections.append(det)
    return detections


def feature_rows(
    seq: str,
    frame: int,
    stage: str,
    tracks: Sequence[object],
    detections: Sequence[object],
    image_area: float,
) -> List[dict]:
    rows: List[dict] = []
    if len(tracks) == 0 or len(detections) == 0:
        return rows

    crowd_density = (len(detections) / max(float(image_area), 1.0)) * 100000.0
    for t_idx, track in enumerate(tracks):
        pred_box = np.asarray(track.tlwh, dtype=np.float32)
        pred_center = center_xywh(pred_box)
        pred_area = float(max(1e-6, pred_box[2] * pred_box[3]))
        pred_aspect = float(pred_box[2] / max(1e-6, pred_box[3]))

        if getattr(track, "mean", None) is not None:
            vel = np.asarray([track.mean[4], track.mean[5]], dtype=np.float32)
            speed = float(np.linalg.norm(vel))
        else:
            vel = np.zeros(2, dtype=np.float32)
            speed = 0.0

        covariance = getattr(track, "covariance", None)
        if covariance is not None:
            cov_x = float(max(1e-4, covariance[0, 0]))
            cov_y = float(max(1e-4, covariance[1, 1]))
        else:
            base = max(16.0, 0.05 * pred_area)
            cov_x = base
            cov_y = base
        uncertainty = float(np.log(cov_x + cov_y + 1e-6))
        track_age = float(max(1, getattr(track, "frame_id", 0) - getattr(track, "start_frame", 0) + 1))
        track_gt_id = int(getattr(track, "gt_id", -1))
        track_id = int(getattr(track, "track_id", -1))

        for d_idx, det in enumerate(detections):
            det_box = np.asarray(det.tlwh, dtype=np.float32)
            det_center = center_xywh(det_box)
            displacement = det_center - pred_center
            dx = float(displacement[0])
            dy = float(displacement[1])
            maha = float((dx * dx) / (cov_x + 1e-6) + (dy * dy) / (cov_y + 1e-6))
            det_area = float(max(1e-6, det_box[2] * det_box[3]))
            det_aspect = float(det_box[2] / max(1e-6, det_box[3]))
            det_gt_id = int(getattr(det, "det_gt_id", -1))
            label = int(track_gt_id >= 0 and det_gt_id == track_gt_id)
            row = {
                "seq": seq,
                "frame": int(frame),
                "track_id": track_id,
                "det_index": int(getattr(det, "det_index", d_idx)),
                "stage": stage,
                "stage_track_index": int(t_idx),
                "stage_det_index": int(d_idx),
                "track_gt_id": track_gt_id,
                "det_gt_id": det_gt_id,
                "iou_pred": xywh_iou(pred_box, det_box),
                "maha_dist": maha,
                "motion_cos": cosine(vel, displacement.astype(np.float32)),
                "det_conf": float(getattr(det, "score", 1.0)),
                "track_age": track_age,
                "crowd_density": float(crowd_density),
                "camera_motion": 0.0,
                "uncertainty": uncertainty,
                "speed": speed,
                "area_ratio": float(det_area / pred_area),
                "aspect_diff": float(abs(det_aspect - pred_aspect)),
                "appearance_sim": 0.0,
                "cov_x": cov_x,
                "cov_y": cov_y,
                "dx": dx,
                "dy": dy,
                "abs_dx": abs(dx),
                "abs_dy": abs(dy),
                LABEL_COLUMN: label,
            }
            rows.append(row)
    return rows


class RuntimePairCollector(BYTETracker):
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

    def _log_stage(self, stage: str, tracks: Sequence[object], detections: Sequence[object]) -> None:
        self.rows.extend(
            feature_rows(
                seq=self.seq_name,
                frame=self.frame_id,
                stage=stage,
                tracks=tracks,
                detections=detections,
                image_area=self.image_area,
            )
        )

    def update_with_labels(
        self,
        output_results: np.ndarray,
        det_gt_ids: np.ndarray,
        det_indices: np.ndarray,
        img_info: Tuple[int, int],
        img_size: Tuple[int, int],
    ) -> List[STrack]:
        self.frame_id += 1
        activated_starcks = []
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

        remain_inds = scores > self.args.track_thresh
        inds_low = scores > 0.1
        inds_high = scores < self.args.track_thresh
        inds_second = np.logical_and(inds_low, inds_high)

        dets_second = bboxes[inds_second]
        dets = bboxes[remain_inds]
        scores_keep = scores[remain_inds]
        scores_second = scores[inds_second]
        gt_keep = det_gt_ids[remain_inds]
        gt_second = det_gt_ids[inds_second]
        idx_keep = det_indices[remain_inds]
        idx_second = det_indices[inds_second]

        detections = make_detection_tracks(dets, scores_keep, gt_keep, idx_keep) if len(dets) > 0 else []

        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        STrack.multi_predict(strack_pool)
        self._log_stage("first", strack_pool, detections)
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
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        detections_second = (
            make_detection_tracks(dets_second, scores_second, gt_second, idx_second) if len(dets_second) > 0 else []
        )
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        self._log_stage("second", r_tracked_stracks, detections_second)
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            self._preserve_track_gt(track, det)
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        detections = [detections[i] for i in u_detection]
        self._log_stage("unconfirmed", unconfirmed, detections)
        dists = matching.iou_distance(unconfirmed, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            self._preserve_track_gt(unconfirmed[itracked], detections[idet])
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        for inew in u_detection:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            self._activate_with_gt(track, self.kalman_filter, self.frame_id)
            activated_starcks.append(track)

        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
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
        match_thresh=args.match_thresh,
        mot20=False,
        gatingnet_ckpt=None,
    )
    tracker = RuntimePairCollector(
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


def balance_pairs(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if df.empty:
        return df

    rng = np.random.default_rng(args.seed)
    selected_parts: List[pd.DataFrame] = []
    for _, group in df.groupby(["seq", "frame", "stage"], sort=False):
        pos = group[group[LABEL_COLUMN] == 1]
        neg = group[group[LABEL_COLUMN] == 0]
        if len(pos) == 0:
            neg_target = min(len(neg), args.max_neg_without_pos)
        else:
            neg_target = min(len(neg), int(np.ceil(args.neg_pos_ratio * len(pos))))

        if neg_target > 0:
            work = neg.copy()
            work["hardness"] = (
                work["iou_pred"].clip(lower=0.0)
                + 0.8 / (1.0 + work["maha_dist"].clip(lower=0.0))
                + 0.25 * (work["det_gt_id"] >= 0).astype(np.float32)
                + 0.15 * work["det_conf"].clip(lower=0.0)
            )
            hard_target = int(round(args.hard_negative_ratio * neg_target))
            hard_target = min(max(0, hard_target), neg_target)
            hard = work.sort_values("hardness", ascending=False).iloc[:hard_target]
            remaining = work.drop(index=hard.index)
            random_target = neg_target - len(hard)
            if random_target > 0 and len(remaining) > 0:
                random_neg = remaining.sample(
                    n=min(random_target, len(remaining)),
                    random_state=int(rng.integers(0, 2**31 - 1)),
                )
                neg_keep = pd.concat([hard, random_neg], ignore_index=False)
            else:
                neg_keep = hard
            neg_keep = neg_keep.drop(columns=["hardness"], errors="ignore")
        else:
            neg_keep = neg.iloc[0:0]

        selected_parts.append(pd.concat([pos, neg_keep], ignore_index=False))

    out = pd.concat(selected_parts, ignore_index=True)
    if len(out) > args.max_total_pairs:
        pos = out[out[LABEL_COLUMN] == 1]
        neg = out[out[LABEL_COLUMN] == 0]
        neg_budget = max(0, args.max_total_pairs - len(pos))
        if len(neg) > neg_budget:
            neg = neg.sample(n=neg_budget, random_state=args.seed)
        out = pd.concat([pos, neg], ignore_index=True)

    cols = META_COLUMNS + [
        "stage",
        "stage_track_index",
        "stage_det_index",
        "track_gt_id",
        "det_gt_id",
    ] + FEATURE_COLUMNS + [LABEL_COLUMN]
    return out[cols].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)


def build_split(seqs: Iterable[str], args: argparse.Namespace) -> pd.DataFrame:
    parts = []
    for seq in seqs:
        print(f"[collect] {seq}", flush=True)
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
    p = argparse.ArgumentParser(description="Build GatingNet training pairs from ByteTrack runtime association matrices.")
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "MOT17")
    p.add_argument("--split", choices=["train", "val", "all"], default="train")
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--raw-csv", type=Path, default=None)
    p.add_argument("--det-gt-iou", type=float, default=0.5)
    p.add_argument("--track-thresh", type=float, default=0.5)
    p.add_argument("--match-thresh", type=float, default=0.8)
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
