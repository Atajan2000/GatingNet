from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


class GatingNetPairGate:
    """Lightweight adapter that scores det-track pairs with trained GatingNet."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: str = "cpu",
        threshold: float = 0.0,
        margin_weight: float = 0.0,
        mode: str = "hybrid",
        rescue_iou: float = 0.3,
        rescue_best: bool = True,
    ) -> None:
        if torch is None:
            raise RuntimeError("GatingNet adapter requires PyTorch, but it is not available.")
        root = Path(__file__).resolve().parents[3]
        src_dir = root / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from gatingnet.constants import FEATURE_COLUMNS  # pylint: disable=import-error
        from gatingnet.eval import load_model  # pylint: disable=import-error

        dev = torch.device(device if device in {"cpu", "cuda"} else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, mean, std = load_model(Path(ckpt_path), device=dev)
        self.device = dev
        self.feature_columns = FEATURE_COLUMNS
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.threshold = float(threshold)
        self.margin_weight = float(margin_weight)
        self.mode = str(mode).lower().strip()
        if self.mode not in {"hard", "soft", "hybrid"}:
            raise ValueError(f"Unsupported GatingNet mode: {mode}. Use hard/soft/hybrid.")
        self.rescue_iou = float(rescue_iou)
        self.rescue_best = bool(rescue_best)
        self.uses_hard_mask = self.mode in {"hard", "hybrid"}

    @staticmethod
    def _centers_xyxy(boxes: np.ndarray) -> np.ndarray:
        return np.stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5), axis=1)

    @staticmethod
    def _iou_matrix(dets_xyxy: np.ndarray, trks_xyxy: np.ndarray) -> np.ndarray:
        if len(dets_xyxy) == 0 or len(trks_xyxy) == 0:
            return np.zeros((len(dets_xyxy), len(trks_xyxy)), dtype=np.float32)
        d = np.expand_dims(dets_xyxy, 1)
        t = np.expand_dims(trks_xyxy, 0)
        xx1 = np.maximum(d[..., 0], t[..., 0])
        yy1 = np.maximum(d[..., 1], t[..., 1])
        xx2 = np.minimum(d[..., 2], t[..., 2])
        yy2 = np.minimum(d[..., 3], t[..., 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_d = np.maximum(0.0, d[..., 2] - d[..., 0]) * np.maximum(0.0, d[..., 3] - d[..., 1])
        area_t = np.maximum(0.0, t[..., 2] - t[..., 0]) * np.maximum(0.0, t[..., 3] - t[..., 1])
        return (inter / (area_d + area_t - inter + 1e-8)).astype(np.float32)

    def gate(
        self,
        detections: np.ndarray,  # [N,5] xyxy+score
        trackers: np.ndarray,    # [M,5] xyxy+dummy
        velocities: np.ndarray,  # [M,2]
        track_ages: Optional[np.ndarray] = None,  # [M]
        track_covs: Optional[np.ndarray] = None,  # [M,2] cov_x,cov_y
        img_area: float = 1920.0 * 1080.0,
        camera_motion_mag: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_det = int(detections.shape[0])
        n_trk = int(trackers.shape[0])
        if n_det == 0 or n_trk == 0:
            return np.zeros((n_det, n_trk), dtype=bool), np.zeros((n_det, n_trk), dtype=np.float32)

        det_boxes = detections[:, :4].astype(np.float32)
        trk_boxes = trackers[:, :4].astype(np.float32)
        det_conf = detections[:, 4].astype(np.float32)
        iou = self._iou_matrix(det_boxes, trk_boxes)  # [N,M]

        det_centers = self._centers_xyxy(det_boxes)   # [N,2]
        trk_centers = self._centers_xyxy(trk_boxes)   # [M,2]
        dx = det_centers[:, 0:1] - trk_centers[None, :, 0]
        dy = det_centers[:, 1:2] - trk_centers[None, :, 1]

        if track_covs is None or len(track_covs) != n_trk:
            cov_x = np.full((n_trk,), 64.0, dtype=np.float32)
            cov_y = np.full((n_trk,), 64.0, dtype=np.float32)
        else:
            cov_x = np.clip(track_covs[:, 0].astype(np.float32), 1e-4, None)
            cov_y = np.clip(track_covs[:, 1].astype(np.float32), 1e-4, None)
        maha = (dx * dx) / (cov_x[None, :] + 1e-6) + (dy * dy) / (cov_y[None, :] + 1e-6)

        trk_vel = velocities.astype(np.float32) if len(velocities) == n_trk else np.zeros((n_trk, 2), dtype=np.float32)
        disp = np.stack((dy, dx), axis=2)  # [N,M,2], order consistent with OC-SORT velocity
        vel = trk_vel[None, :, :]
        disp_norm = np.linalg.norm(disp, axis=2) + 1e-6
        vel_norm = np.linalg.norm(vel, axis=2) + 1e-6
        motion_cos = (disp[..., 0] * vel[..., 0] + disp[..., 1] * vel[..., 1]) / (disp_norm * vel_norm)
        motion_cos = np.clip(motion_cos, -1.0, 1.0).astype(np.float32)

        if track_ages is None or len(track_ages) != n_trk:
            trk_age = np.ones((n_trk,), dtype=np.float32)
        else:
            trk_age = np.maximum(1.0, track_ages.astype(np.float32))
        crowd_density = float(n_det / max(1.0, img_area) * 100000.0)
        uncertainty = np.log(cov_x + cov_y + 1e-6).astype(np.float32)
        speed = np.linalg.norm(trk_vel, axis=1).astype(np.float32)

        trk_w = np.maximum(1e-3, trk_boxes[:, 2] - trk_boxes[:, 0])
        trk_h = np.maximum(1e-3, trk_boxes[:, 3] - trk_boxes[:, 1])
        det_w = np.maximum(1e-3, det_boxes[:, 2] - det_boxes[:, 0])
        det_h = np.maximum(1e-3, det_boxes[:, 3] - det_boxes[:, 1])
        trk_area = trk_w * trk_h
        det_area = det_w * det_h
        area_ratio = (det_area[:, None] / (trk_area[None, :] + 1e-6)).astype(np.float32)
        det_aspect = (det_w / det_h).astype(np.float32)
        trk_aspect = (trk_w / trk_h).astype(np.float32)
        aspect_diff = np.abs(det_aspect[:, None] - trk_aspect[None, :]).astype(np.float32)

        # Build [N,M,D] feature tensor in the exact training order.
        f = {
            "iou_pred": iou,
            "maha_dist": maha.astype(np.float32),
            "motion_cos": motion_cos,
            "det_conf": np.repeat(det_conf[:, None], n_trk, axis=1),
            "track_age": np.repeat(trk_age[None, :], n_det, axis=0),
            "crowd_density": np.full((n_det, n_trk), crowd_density, dtype=np.float32),
            "camera_motion": np.full((n_det, n_trk), float(camera_motion_mag), dtype=np.float32),
            "uncertainty": np.repeat(uncertainty[None, :], n_det, axis=0),
            "speed": np.repeat(speed[None, :], n_det, axis=0),
            "area_ratio": area_ratio,
            "aspect_diff": aspect_diff,
            "appearance_sim": np.zeros((n_det, n_trk), dtype=np.float32),
            "cov_x": np.repeat(cov_x[None, :], n_det, axis=0),
            "cov_y": np.repeat(cov_y[None, :], n_det, axis=0),
            "dx": dx.astype(np.float32),
            "dy": dy.astype(np.float32),
            "abs_dx": np.abs(dx).astype(np.float32),
            "abs_dy": np.abs(dy).astype(np.float32),
        }
        x = np.stack([f[k] for k in self.feature_columns], axis=2)  # [N,M,D]
        x_flat = x.reshape(-1, x.shape[2])
        x_flat = ((x_flat - self.mean[None, :]) / self.std[None, :]).astype(np.float32)
        geom_flat = np.stack(
            [
                f["dx"].reshape(-1),
                f["dy"].reshape(-1),
                f["cov_x"].reshape(-1),
                f["cov_y"].reshape(-1),
            ],
            axis=1,
        ).astype(np.float32)

        x_t = torch.from_numpy(x_flat).to(self.device)
        geom_t = torch.from_numpy(geom_flat).to(self.device)
        with torch.no_grad():
            out = self.model(x_t, geom_t)
            margin = (out["validity"] - out["threshold"]).detach().cpu().numpy().reshape(n_det, n_trk)

        if self.mode == "soft":
            keep = np.ones((n_det, n_trk), dtype=bool)
        else:
            keep = margin >= self.threshold
            if self.mode == "hybrid":
                keep = np.logical_or(keep, iou >= self.rescue_iou)
            if self.rescue_best:
                # Recall safety: preserve best candidate per detection and per track.
                best_trk_per_det = np.argmax(margin, axis=1)
                keep[np.arange(n_det), best_trk_per_det] = True
                best_det_per_trk = np.argmax(margin, axis=0)
                keep[best_det_per_trk, np.arange(n_trk)] = True
        return keep.astype(bool), margin.astype(np.float32)
