"""Refining a ground fit against the painted lines in the frame (ground.refine)."""

from __future__ import annotations

import numpy as np
import pytest

LENGTH, WIDTH = 160.0, 141.0


def camera_behind_goal(shift_px=(0.0, 0.0)) -> np.ndarray:
    """A homography (ground metres -> 1920 x 1080 pixels) looking down the ground from behind the L goal."""
    from footylab.keypoints.geometry import fit_homography

    ground = np.array([[-80.0, 30.0], [-80.0, -30.0], [0.0, -25.0], [0.0, 25.0]])  # far wing on the left: not mirrored
    image = np.array([[300.0, 1000.0], [1620.0, 1000.0], [1250.0, 300.0], [670.0, 300.0]]) + np.asarray(shift_px)
    return fit_homography(ground, image)


def frame_with_lines(homography: np.ndarray) -> np.ndarray:
    """Grass with the template's painted lines drawn pale and thin, as a camera shows them."""
    cv2 = pytest.importorskip("cv2")
    from footylab.keypoints.geometry import project
    from footylab.keypoints.schema import ground_lines

    rng = np.random.default_rng(0)
    image = np.clip(rng.normal((60, 140, 70), 3, (1080, 1920, 3)), 0, 255).astype(np.uint8)
    for line in ground_lines(LENGTH, WIDTH):
        if line.painted:
            pixels, in_front = project(homography, line.points)
            cv2.polylines(image, [pixels[in_front].astype(np.int32)], False, (165, 205, 175), 3, cv2.LINE_AA)
    return image


def ground_error_m(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Median metres between where two homographies put the same pixels on the ground."""
    from footylab.keypoints.geometry import project

    pixels = np.array([[x, y] for x in range(200, 1800, 200) for y in range(350, 1050, 150)], float)
    a, _ = project(np.linalg.inv(estimate), pixels)
    b, _ = project(np.linalg.inv(truth), pixels)
    return float(np.median(np.linalg.norm(a - b, axis=1)))


def test_a_fit_some_metres_off_is_moved_back_onto_the_painted_lines():
    pytest.importorskip("scipy")
    from footylab.ground.refine import refine_homography

    truth = camera_behind_goal()
    start = camera_behind_goal(shift_px=(14.0, -9.0))         # the keypoint model's error is ~20 px
    image = frame_with_lines(truth)

    result = refine_homography(image, start, LENGTH, WIDTH)

    assert result.refined and result.on_line_after > result.on_line_before
    assert ground_error_m(result.homography, truth) < 0.3 * ground_error_m(start, truth)


def test_without_painted_lines_the_fit_is_kept_as_it_was():
    pytest.importorskip("scipy")
    from footylab.ground.refine import refine_homography

    start = camera_behind_goal()
    grass = frame_with_lines(np.diag([1e-6, 1e-6, 1.0]))      # lines drawn nowhere near the frame

    result = refine_homography(grass, start, LENGTH, WIDTH)

    assert not result.refined and np.allclose(result.homography, start)


def test_the_line_mask_keeps_thin_pale_lines_and_not_broad_white_or_bright_colour():
    cv2 = pytest.importorskip("cv2")
    from footylab.ground.refine import line_mask

    image = np.full((200, 300, 3), (60, 140, 70), np.uint8)    # grass (BGR)
    cv2.line(image, (10, 50), (290, 50), (165, 205, 175), 3)   # a painted line
    image[100:160, 20:120] = (240, 240, 240)                   # a broad white patch (a logo)
    image[100:106, 180:280] = (30, 110, 240)                   # a thin bright orange strip (kit)

    mask = line_mask(image)

    assert mask[49:52, 30:270].mean() > 0.5
    assert mask[115:145, 35:105].mean() < 0.05
    assert mask[100:106, 185:275].mean() < 0.05
