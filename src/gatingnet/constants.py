"""Shared constants."""

FEATURE_COLUMNS = [
    "iou_pred",
    "maha_dist",
    "motion_cos",
    "det_conf",
    "track_age",
    "crowd_density",
    "camera_motion",
    "uncertainty",
    "speed",
    "area_ratio",
    "aspect_diff",
    "appearance_sim",
    "cov_x",
    "cov_y",
    "dx",
    "dy",
    "abs_dx",
    "abs_dy",
]

GEOM_COLUMNS = ["dx", "dy", "cov_x", "cov_y"]
META_COLUMNS = ["seq", "frame", "track_id", "det_index"]
LABEL_COLUMN = "label"

