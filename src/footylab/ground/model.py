"""The keypoint model: load a trained RF-DETR keypoint checkpoint and predict one frame.

rf-detr (and torch) are imported only when a model is loaded, so the rest of footylab works without
them. Install the `cv` extra plus rf-detr's develop build (see tools/train_keypoints.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

KEYPOINTS = 40               # the schema's ground keypoints, in schema order
DETECTION_THRESHOLD = 0.3    # the ground instance's score; the keypoints carry their own confidence


def load_model(checkpoint: Path, device: str = "cpu"):
    """The trained model in `checkpoint` (e.g. checkpoint_best_ema.pth), on "cpu" or "cuda"."""
    try:
        from rfdetr import from_checkpoint
    except ImportError as error:
        raise RuntimeError("The keypoint model needs rf-detr: install the cv extra and rf-detr's develop build "
                           "(see tools/train_keypoints.py).") from error
    return from_checkpoint(str(checkpoint), device=device)


def predict_keypoints(model, image_bgr: np.ndarray) -> np.ndarray | None:
    """(40, 3) array of x, y, confidence for the most confident ground instance, or None if no ground."""
    rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
    key_points = model.predict(rgb, threshold=DETECTION_THRESHOLD, include_source_image=False)
    if len(key_points) == 0:
        return None
    best = int(np.argmax(key_points.detection_confidence))
    return np.c_[key_points.xy[best][:KEYPOINTS], key_points.keypoint_confidence[best][:KEYPOINTS]]
