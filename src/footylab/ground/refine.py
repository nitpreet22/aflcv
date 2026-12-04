"""Refine a ground homography against the painted lines in the frame.

The keypoint model's fit can sit metres off (keypoint error ~20 px; on bounce 18 behind the L goal the fitted
centre and goal squares sat visibly beside the painted ones). The painted lines themselves are in the frame:

1. line_mask: pixels of painted lines, thin structures lighter and paler than the grass around them (a
   top-hat on lightness and a black-hat on saturation, both thinner than LINE_TOPHAT_PX; paler leaves out
   bright kit colours), kept only on the ground as the current fit sees it.
2. A distance map: each pixel's distance to the nearest line pixel.
3. Samples every SAMPLE_M along the template's painted lines (keypoints.schema.ground_lines; the boundary is
   left out: the elliptical model is only approximate).
4. Least squares on H, parameterised by where four control points (spread over the samples in view) land in
   the image, so every parameter is in pixels: minimise the distance from each projected sample to the
   nearest line pixel, robustly, with distances capped (CAPS_PX, coarse to fine) so a line far away (often
   the wrong one) pulls nothing.
5. The refined H is kept only if MIN_GAIN more of the samples land on a line (within ON_LINE_PX), it
   doesn't mirror the ground, and no control point ran away (MAX_MOVE_PX); otherwise the original is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from footylab.keypoints.geometry import fit_homography, is_mirrored, project
from footylab.keypoints.schema import ground_lines

LINE_TOPHAT_PX = 15        # painted lines are ~3-10 px wide in these views; players and logos are wider
LINE_MIN_TOPHAT = 18       # lightness (0-255) above the local background to count as a line
LINE_MIN_SATURATION_DROP = 15  # HSV saturation below the local background: a thin white line on grass reads
                               # ~113 against the grass's ~150 (blended with the green), not white's ~0
SAMPLE_M = 0.5
CAPS_PX = (40.0, 15.0)
ROBUST_SCALE_PX = 3.0
ON_LINE_PX = 3.0
MIN_GAIN = 0.05            # the refined fit must put this much more of the samples on a line
MAX_MOVE_PX = 250.0        # a control point moving further than this is a runaway, not a correction
                           # (bounce 18 behind the L goal needed ~200 px: the fit was metres off)
MIN_SAMPLES = 60           # fewer samples in view than this: too little line to refine against
KEYPOINT_ERROR_PX = 20.0   # the keypoint model's typical error (median 19.5 px on held-out frames)
KEYPOINT_SHARE = 0.25      # the keypoints' share of the fit's evidence, against the lines' (see refine_homography)


@dataclass
class Refinement:
    homography: np.ndarray
    refined: bool
    on_line_before: float   # share of in-view samples within ON_LINE_PX of a line pixel
    on_line_after: float
    moved_px: float          # largest control-point move of the candidate (even if not kept)
    samples: int
    candidate: np.ndarray | None = None  # the optimised H, kept or not (for review)


def line_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of painted-line pixels (anywhere in the frame; refine_homography keeps the ground part)."""
    import cv2

    lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    saturation = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_TOPHAT_PX, LINE_TOPHAT_PX))
    brighter = cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, kernel)       # lighter than the local background
    paler = cv2.morphologyEx(saturation, cv2.MORPH_BLACKHAT, kernel)       # less saturated than it
    return (brighter >= LINE_MIN_TOPHAT) & (paler >= LINE_MIN_SATURATION_DROP)


def template_samples(length_m: float, width_m: float) -> np.ndarray:
    """Ground points every SAMPLE_M along the painted lines (not the approximate boundary)."""
    samples = []
    for line in ground_lines(length_m, width_m):
        if not line.painted:
            continue
        points = np.asarray(line.points, dtype=float)
        for start, end in zip(points[:-1], points[1:]):
            steps = max(1, int(np.ceil(np.linalg.norm(end - start) / SAMPLE_M)))
            samples.extend(start + (end - start) * k / steps for k in range(steps))
    return np.asarray(samples)


def refine_homography(image_bgr: np.ndarray, homography: np.ndarray, length_m: float, width_m: float,
                      keypoints: tuple[np.ndarray, np.ndarray] | None = None) -> Refinement:
    """H moved onto the frame's painted lines when that clearly helps; else H as given (see module doc).

    keypoints: (ground points, image points) the fit came from. They anchor where along the lines things are,
    which lines alone can't pin down when only a few segments are in view (the side camera): each keypoint's
    miss counts in units of KEYPOINT_ERROR_PX, and all of them together weigh KEYPOINT_SHARE of the evidence."""
    import cv2
    from scipy.optimize import least_squares

    height, width = image_bgr.shape[:2]
    samples = template_samples(length_m, width_m)
    pixels, in_front = project(homography, samples)
    inside = in_front & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    samples = samples[inside]
    if len(samples) < MIN_SAMPLES:
        return Refinement(homography, False, 0.0, 0.0, 0.0, len(samples), None)

    mask = line_mask(image_bgr) & _ground_region(homography, length_m, width_m, width, height)
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    control_ground = _control_points(samples)
    start, _ = project(homography, control_ground)

    if keypoints is not None and len(keypoints[0]):
        keypoint_ground, keypoint_image = (np.asarray(k, dtype=float).reshape(-1, 2) for k in keypoints)
        # each of the n keypoints weighs as many line samples as makes KEYPOINT_SHARE of the total
        per_keypoint = np.sqrt(KEYPOINT_SHARE / (1 - KEYPOINT_SHARE) * len(samples) / len(keypoint_ground))
    else:
        keypoint_ground = None

    def residuals(flat: np.ndarray, cap: float) -> np.ndarray:
        candidate = fit_homography(control_ground, flat.reshape(4, 2))
        lines = np.minimum(_distance_at(distance, *project(candidate, samples)), cap)
        if keypoint_ground is None:
            return lines
        misses = np.linalg.norm(project(candidate, keypoint_ground)[0] - keypoint_image, axis=1)
        return np.r_[lines, per_keypoint * ROBUST_SCALE_PX * misses / KEYPOINT_ERROR_PX]

    flat = start.ravel()
    for cap in CAPS_PX:
        flat = least_squares(residuals, flat, args=(cap,), loss="soft_l1", f_scale=ROBUST_SCALE_PX,
                             diff_step=1e-3, max_nfev=200).x
    candidate = fit_homography(control_ground, flat.reshape(4, 2))
    before = float(np.mean(_distance_at(distance, *project(homography, samples)) <= ON_LINE_PX))
    after = float(np.mean(_distance_at(distance, *project(candidate, samples)) <= ON_LINE_PX))
    moved = float(np.linalg.norm(flat.reshape(4, 2) - start, axis=1).max())
    keep = after >= before + MIN_GAIN and moved <= MAX_MOVE_PX and not is_mirrored(candidate, samples)
    return Refinement(candidate if keep else homography, keep, round(before, 3), round(after, 3), round(moved, 1),
                      len(samples), candidate)


def _distance_at(distance: np.ndarray, pixels: np.ndarray, in_front: np.ndarray) -> np.ndarray:
    """Distance-map values at (sub)pixel positions, bilinear; a large value off the frame or behind the camera."""
    height, width = distance.shape
    x, y = pixels[:, 0], pixels[:, 1]
    valid = in_front & (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    values = np.full(len(pixels), 1e3)
    x0, y0 = np.floor(x[valid]).astype(int), np.floor(y[valid]).astype(int)
    fx, fy = x[valid] - x0, y[valid] - y0
    values[valid] = (distance[y0, x0] * (1 - fx) * (1 - fy) + distance[y0, x0 + 1] * fx * (1 - fy)
                     + distance[y0 + 1, x0] * (1 - fx) * fy + distance[y0 + 1, x0 + 1] * fx * fy)
    return values


def _control_points(samples: np.ndarray) -> np.ndarray:
    """Four ground points spread over the samples in view: the corners of their bounding box, pulled in a little."""
    low, high = samples.min(axis=0), samples.max(axis=0)
    inset = 0.1 * (high - low)
    low, high = low + inset, high - inset
    return np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])


def _ground_region(homography: np.ndarray, length_m: float, width_m: float, width: int, height: int) -> np.ndarray:
    """Pixels on the ground (inside the boundary, grown 5 m) as H sees it: line-like pixels in the stands are not lines."""
    import cv2

    from footylab.keypoints.schema import boundary_half_width

    xs = np.linspace(-length_m / 2 - 5, length_m / 2 + 5, 200)
    half = np.array([boundary_half_width(np.clip(x, -length_m / 2, length_m / 2), length_m, width_m) + 5 for x in xs])
    outline = np.r_[np.c_[xs, -half], np.c_[xs[::-1], half[::-1]]]
    pixels, in_front = project(homography, outline)
    region = np.zeros((height, width), np.uint8)
    if in_front.all():
        cv2.fillPoly(region, [np.clip(pixels, -1e5, 1e5).astype(np.int32)], 1)
    else:  # the outline passes behind the camera: keep the whole frame rather than a wrong polygon
        region[:] = 1
    return region.astype(bool)
