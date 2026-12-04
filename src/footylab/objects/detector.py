"""The player, umpire and ball detector: load a trained RF-DETR detection checkpoint and detect one frame.

The current model (aflcv_models/rfdetr_player_ball, RF-DETR Small, trained on the nitpreets-workspace
"afl player" dataset) also has classes we don't track (number_region, screen, others, Water-Boy);
detect() keeps only ROLES. rf-detr and torch are imported only when a model is loaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROLES = ("player", "umpire", "ball")   # what we track, by the model's class names
PERSON_THRESHOLD = 0.3
BALL_THRESHOLD = 0.2                   # the ball is small and often blurred; take weaker evidence


def load_detector(checkpoint: Path, device: str = "cpu"):
    try:
        from rfdetr import from_checkpoint
    except ImportError as error:
        raise RuntimeError("The detector needs rf-detr: install the cv extra and rf-detr's develop build "
                           "(see tools/train_keypoints.py).") from error
    return from_checkpoint(str(checkpoint), device=device)


def detect(model, image_bgr: np.ndarray):
    """sv.Detections of players, umpires and balls, with data["role"] naming each."""
    rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
    detections = model.predict(rgb, threshold=min(PERSON_THRESHOLD, BALL_THRESHOLD))
    names = list(model.class_names)
    roles = np.array([names[class_id] for class_id in detections.class_id])
    threshold = np.where(roles == "ball", BALL_THRESHOLD, PERSON_THRESHOLD)
    keep = np.isin(roles, ROLES) & (detections.confidence >= threshold)
    detections = detections[keep]
    detections.data["role"] = roles[keep]
    return detections
