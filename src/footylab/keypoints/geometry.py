"""Homography between the ground (metres) and a camera frame (pixels).

The ground is treated as a flat plane, so one 3x3 matrix H maps ground points to image points:
[u, v, w] = H [x, y, 1], pixel = (u / w, v / w). The labelling page fits H the same way (least
squares with H[2][2] = 1, after shifting and scaling both point sets for numerical stability),
so a label refitted here lands on the same pixels the labeller saw.
"""

from __future__ import annotations

import numpy as np

MIN_POINTS = 4


def _normaliser(points: np.ndarray) -> np.ndarray:
    """Similarity transform moving points to their centroid with mean distance sqrt(2) (Hartley)."""
    centre = points.mean(axis=0)
    spread = np.sqrt(((points - centre) ** 2).sum(axis=1)).mean()
    scale = np.sqrt(2) / spread if spread > 0 else 1.0
    return np.array([[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1]])


def fit_homography(ground_xy: np.ndarray, image_xy: np.ndarray) -> np.ndarray:
    """H mapping ground metres to image pixels, from four or more matched points.

    Raises ValueError when there are too few points or they are degenerate (e.g. three of four
    on one line), since the fit then has no unique answer.
    """
    ground_xy = np.asarray(ground_xy, dtype=float)
    image_xy = np.asarray(image_xy, dtype=float)
    if len(ground_xy) < MIN_POINTS or len(ground_xy) != len(image_xy):
        raise ValueError(f"A homography needs at least {MIN_POINTS} matched points, got {len(ground_xy)}.")
    ground_norm, image_norm = _normaliser(ground_xy), _normaliser(image_xy)
    g = _apply(ground_norm, ground_xy)
    p = _apply(image_norm, image_xy)

    # Each match gives two linear equations in the eight unknowns h11..h32 (h33 = 1).
    rows, targets = [], []
    for (x, y), (u, v) in zip(g, p):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        targets.extend([u, v])
    solution, _, rank, _ = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)
    if rank < 8:
        raise ValueError("The points are degenerate (too many on one line); spread them across the ground.")
    normalised = np.append(solution, 1.0).reshape(3, 3)
    homography = np.linalg.inv(image_norm) @ normalised @ ground_norm
    return homography / homography[2, 2]


def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    projected = np.c_[points, np.ones(len(points))] @ matrix.T
    return projected[:, :2] / projected[:, 2:3]


def project(homography: np.ndarray, ground_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image pixels for ground points, and a mask of the points in front of the camera.

    Points behind the camera (w <= 0) still get numbers, but they are meaningless; use the mask.
    """
    ground_xy = np.asarray(ground_xy, dtype=float).reshape(-1, 2)
    projected = np.c_[ground_xy, np.ones(len(ground_xy))] @ np.asarray(homography, dtype=float).T
    in_front = projected[:, 2] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = projected[:, :2] / projected[:, 2:3]
    return pixels, in_front


def is_mirrored(homography: np.ndarray, ground_xy: np.ndarray) -> bool:
    """True when H flips the ground over, i.e. the labeller swapped near and far (or the two ends).

    A camera looking down at the ground turns its anticlockwise axes clockwise in the image (image
    y points down), so the local Jacobian at the labelled points' centroid has a negative
    determinant. A mirrored labelling fits just as well, so this is the only way to catch it.
    """
    centre = np.asarray(ground_xy, dtype=float).mean(axis=0)
    (origin, step_x, step_y), _ = project(homography, [centre, centre + [1, 0], centre + [0, 1]])
    along_x, along_y = step_x - origin, step_y - origin
    return float(along_x[0] * along_y[1] - along_x[1] * along_y[0]) > 0


def slide_along_lines(homography: np.ndarray, ground_xy: np.ndarray, along: np.ndarray,
                      clicked_xy: np.ndarray) -> np.ndarray:
    """Move each clicked point along its painted line to where H puts the defined spot.

    Only the click's offset across the line is kept: a labeller can see where a line is, but not
    where "25 degrees round the arc" is along it.
    """
    ground_xy, along = np.asarray(ground_xy, dtype=float), np.asarray(along, dtype=float)
    template, _ = project(homography, ground_xy)
    ahead, _ = project(homography, ground_xy + 0.5 * along)  # half a metre along the line
    direction = ahead - template
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    offset = np.asarray(clicked_xy, dtype=float) - template
    along_part = (offset * direction).sum(axis=1, keepdims=True) * direction
    return template + offset - along_part


def fit_to_markings(
    corner_ground: np.ndarray, corner_image: np.ndarray,
    line_ground: np.ndarray, line_along: np.ndarray, line_clicked: np.ndarray,
    iterations: int = 50, settled_px: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """H from corner clicks (used as clicked) and line clicks (used only across their line).

    Starts from the corners alone when there are four, else from every click as placed; then
    alternates sliding the line clicks along their lines and refitting until they stop moving.
    Returns H and the slid line points (the positions to label them at).
    """
    corner_ground = np.asarray(corner_ground, dtype=float).reshape(-1, 2)
    corner_image = np.asarray(corner_image, dtype=float).reshape(-1, 2)
    line_ground = np.asarray(line_ground, dtype=float).reshape(-1, 2)
    line_clicked = np.asarray(line_clicked, dtype=float).reshape(-1, 2)
    if len(corner_ground) >= MIN_POINTS:
        homography = fit_homography(corner_ground, corner_image)
    else:
        homography = fit_homography(np.r_[corner_ground, line_ground], np.r_[corner_image, line_clicked])
    slid = line_clicked
    for _ in range(iterations if len(line_ground) else 0):
        previous = slid
        slid = slide_along_lines(homography, line_ground, line_along, line_clicked)
        homography = fit_homography(np.r_[corner_ground, line_ground], np.r_[corner_image, slid])
        if np.abs(slid - previous).max() < settled_px:
            break
    return homography, slid


def reprojection_errors(homography: np.ndarray, ground_xy: np.ndarray, image_xy: np.ndarray) -> np.ndarray:
    """Pixel distance between each labelled point and where H puts it."""
    pixels, _ = project(homography, ground_xy)
    return np.sqrt(((pixels - np.asarray(image_xy, dtype=float)) ** 2).sum(axis=1))
