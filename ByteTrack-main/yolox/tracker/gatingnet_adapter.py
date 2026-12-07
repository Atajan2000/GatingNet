from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gatingnet.constants import FEATURE_COLUMNS, GEOM_COLUMNS  # noqa: E402
from gatingnet.eval import load_model  # noqa: E402


def _center_xywh(box: np.ndarray) -> np.ndarray:
    return np.asarray([box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]], dtype=np.float32)


def _iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = [float(x) for x in a]
    bx1, by1, bw, bh = [float(x) for x in b]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return float(inter / union) if union > 0.0 else 0.0


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = float(np.linalg.norm(a))
    bn = float(np.linalg.norm(b))
    if an <= 1e-6 or bn <= 1e-6:
        return 0.0
    return float(np.dot(a, b) / (an * bn))


class GatingNetByteAdapter:
    """Applies a trained GatingNet model to ByteTrack association cost matrices."""

    def __init__(
        self,
        ckpt_path: str | Path,
        mode: str = "fuse",
        weight: float = 0.25,
        keep_threshold: float = 0.5,
        hard_reject_threshold: float = 0.0,
        score_source: str = "keep_prob",
        device: str = "cpu",
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.mode = mode
        self.weight = float(weight)
        self.keep_threshold = float(keep_threshold)
        self.hard_reject_threshold = float(hard_reject_threshold)
        self.score_source = score_source
        self.device = torch.device(device)
        self.model, self.mean, self.std = load_model(self.ckpt_path, device=self.device)

    def _features(
        self,
        tracks: Sequence[object],
        detections: Sequence[object],
        image_area: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = []
        geoms = []
        crowd_density = (len(detections) / max(float(image_area), 1.0)) * 100000.0
        for track in tracks:
            pred_box = np.asarray(track.tlwh, dtype=np.float32)
            pred_center = _center_xywh(pred_box)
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

            for det in detections:
                det_box = np.asarray(det.tlwh, dtype=np.float32)
                det_center = _center_xywh(det_box)
                displacement = det_center - pred_center
                dx = float(displacement[0])
                dy = float(displacement[1])
                maha = float((dx * dx) / (cov_x + 1e-6) + (dy * dy) / (cov_y + 1e-6))
                det_area = float(max(1e-6, det_box[2] * det_box[3]))
                det_aspect = float(det_box[2] / max(1e-6, det_box[3]))
                row = {
                    "iou_pred": _iou_xywh(pred_box, det_box),
                    "maha_dist": maha,
                    "motion_cos": _cosine(vel, displacement.astype(np.float32)),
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
                }
                rows.append([row[c] for c in FEATURE_COLUMNS])
                geoms.append([row[c] for c in GEOM_COLUMNS])
        if not rows:
            return (
                np.zeros((0, len(FEATURE_COLUMNS)), dtype=np.float32),
                np.zeros((0, len(GEOM_COLUMNS)), dtype=np.float32),
            )
        return np.asarray(rows, dtype=np.float32), np.asarray(geoms, dtype=np.float32)

    def score_matrix(self, tracks: Sequence[object], detections: Sequence[object], image_area: float) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)
        x, geom = self._features(tracks, detections, image_area)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            out = self.model(
                torch.from_numpy(x).to(self.device),
                torch.from_numpy(geom).to(self.device),
            )
        if self.score_source == "validity":
            score = out["validity"].detach().cpu().numpy()
        elif self.score_source == "margin":
            score = (out["validity"] - out["threshold"]).detach().cpu().numpy()
            score = 1.0 / (1.0 + np.exp(-score / max(1e-6, self.model.keep_temperature)))
        else:
            score = out["keep_prob"].detach().cpu().numpy()
        return score.reshape(len(tracks), len(detections)).astype(np.float32)

    def apply(self, cost_matrix: np.ndarray, tracks: Sequence[object], detections: Sequence[object], image_area: float) -> np.ndarray:
        if cost_matrix.size == 0 or self.mode == "none":
            return cost_matrix
        scores = self.score_matrix(tracks, detections, image_area)
        out = cost_matrix.copy()
        if self.mode == "mask":
            out[scores < self.keep_threshold] = 1e5
        elif self.mode == "fuse":
            out = (1.0 - self.weight) * out + self.weight * (1.0 - scores)
        elif self.mode == "hybrid":
            out = (1.0 - self.weight) * out + self.weight * (1.0 - scores)
            if self.hard_reject_threshold > 0.0:
                out[scores < self.hard_reject_threshold] = 1e5
        elif self.mode == "boost":
            out = out - self.weight * scores
            out = np.clip(out, 0.0, None)
        else:
            raise ValueError(f"Unknown GatingNet ByteTrack mode: {self.mode}")
        return out
