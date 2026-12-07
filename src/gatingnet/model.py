"""GatingNet model and loss."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GatingNetOutput:
    gate_radius: torch.Tensor
    gate_ratio: torch.Tensor
    gate_angle: torch.Tensor
    threshold: torch.Tensor
    validity: torch.Tensor
    keep_prob: torch.Tensor
    elliptical_distance: torch.Tensor


class GatingNet(nn.Module):
    """Adaptive gating network for association-only MOT experiments."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        gate_logit_scale: float = 2.0,
        keep_temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.gate_logit_scale = gate_logit_scale
        self.keep_temperature = keep_temperature
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.radius_head = nn.Linear(hidden_dim, 1)
        self.ratio_head = nn.Linear(hidden_dim, 1)
        self.angle_head = nn.Linear(hidden_dim, 1)
        self.threshold_head = nn.Linear(hidden_dim, 1)
        self.score_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _elliptical_distance(
        dx: torch.Tensor,
        dy: torch.Tensor,
        cov_x: torch.Tensor,
        cov_y: torch.Tensor,
        radius: torch.Tensor,
        ratio: torch.Tensor,
        angle: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        sigma_x = torch.sqrt(torch.clamp(cov_x, min=eps))
        sigma_y = torch.sqrt(torch.clamp(cov_y, min=eps))
        major_axis = radius * ratio * sigma_x + eps
        minor_axis = radius / ratio * sigma_y + eps
        c = torch.cos(angle)
        s = torch.sin(angle)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        return torch.sqrt((u / major_axis) ** 2 + (v / minor_axis) ** 2 + eps)

    def forward(self, x: torch.Tensor, geom: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: standardized feature tensor [B, D]
            geom: raw geometric tensor [B, 4] = [dx, dy, cov_x, cov_y]
        """
        h = self.backbone(x)
        gate_radius = F.softplus(self.radius_head(h).squeeze(-1)) + 0.25
        gate_ratio = torch.exp(torch.clamp(self.ratio_head(h).squeeze(-1), min=-1.2, max=1.2))
        gate_angle = math.pi * torch.tanh(self.angle_head(h).squeeze(-1))
        threshold = torch.sigmoid(self.threshold_head(h).squeeze(-1))
        base_logit = self.score_head(h).squeeze(-1)

        dx = geom[:, 0]
        dy = geom[:, 1]
        cov_x = torch.clamp(geom[:, 2], min=1e-4)
        cov_y = torch.clamp(geom[:, 3], min=1e-4)
        d = self._elliptical_distance(dx, dy, cov_x, cov_y, gate_radius, gate_ratio, gate_angle)

        validity_logit = base_logit + self.gate_logit_scale * (1.0 - d)
        validity = torch.sigmoid(validity_logit)
        keep_prob = torch.sigmoid((validity - threshold) / self.keep_temperature)

        return {
            "gate_radius": gate_radius,
            "gate_ratio": gate_ratio,
            "gate_angle": gate_angle,
            "threshold": threshold,
            "validity": validity,
            "keep_prob": keep_prob,
            "elliptical_distance": d,
        }


def gatingnet_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    lambda_keep: float = 0.7,
    lambda_geo: float = 0.5,
    lambda_reg: float = 1e-3,
    pos_weight_validity: float = 1.0,
    pos_weight_keep: float = 1.0,
    focal_gamma: float = 0.0,
    lambda_fn: float = 0.0,
) -> Dict[str, torch.Tensor]:
    labels = labels.float()

    def _weighted_cls_loss(prob: torch.Tensor, y: torch.Tensor, pos_weight: float, gamma: float) -> torch.Tensor:
        eps = 1e-6
        p = torch.clamp(prob, min=eps, max=1.0 - eps)
        bce = F.binary_cross_entropy(p, y, reduction="none")
        weights = torch.where(y > 0.5, torch.full_like(y, float(pos_weight)), torch.ones_like(y))
        if gamma > 0.0:
            p_t = torch.where(y > 0.5, p, 1.0 - p)
            focal = torch.pow(1.0 - p_t, gamma)
            return (weights * focal * bce).mean()
        return (weights * bce).mean()

    bce_validity = _weighted_cls_loss(
        prob=outputs["validity"],
        y=labels,
        pos_weight=pos_weight_validity,
        gamma=focal_gamma,
    )
    bce_keep = _weighted_cls_loss(
        prob=outputs["keep_prob"],
        y=labels,
        pos_weight=pos_weight_keep,
        gamma=focal_gamma,
    )
    d = outputs["elliptical_distance"]
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    if pos_mask.any():
        geo_pos = (F.relu(d[pos_mask] - 1.0) ** 2).mean()
    else:
        geo_pos = torch.tensor(0.0, device=labels.device)
    if neg_mask.any():
        geo_neg = (F.relu(1.0 - d[neg_mask]) ** 2).mean()
    else:
        geo_neg = torch.tensor(0.0, device=labels.device)
    geo_loss = geo_pos + 0.25 * geo_neg
    reg = ((outputs["threshold"] - 0.5) ** 2).mean()
    # Soft false-negative penalty: useful for recall-first operating regimes.
    fn_soft = (labels * (1.0 - outputs["keep_prob"])).mean()
    total = (
        bce_validity
        + lambda_keep * bce_keep
        + lambda_geo * geo_loss
        + lambda_reg * reg
        + lambda_fn * fn_soft
    )
    return {
        "total": total,
        "bce_validity": bce_validity,
        "bce_keep": bce_keep,
        "geo_loss": geo_loss,
        "reg": reg,
        "fn_soft": fn_soft,
    }
