"""Ground tracks: for each camera, a homography (ground metres -> pixels) at every sampled moment of
the match video, fitted from the keypoint model's predictions, checked, and corrected over time.

One frame (fit_frame): keep the model's confident keypoints inside the picture, fit with RANSAC so a
wrong point is voted out, then apply the checks the training labels pass: not mirrored, enough
points spread over enough ground, and an RMS under the labels' hold-back limit.

Over time (correct_track): a camera moves smoothly, so each fit is summarised by where a few probe
pixels near the bottom of the picture land on the ground. A fit whose probes jump away from both
neighbours, while the neighbours agree with each other, is dropped. A gap of at most MAX_GAP_S
between two agreeing fits (a zoomed-in moment, a player across the lens) is filled by
interpolating their probes. Anything else is left without a ground rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from footylab.keypoints.dataset import HOLD_BACK_RMS_PX, NAMED_FROM_BEHIND_L_GOAL
from footylab.keypoints.geometry import fit_homography, is_mirrored, project, reprojection_errors
from footylab.keypoints.schema import turn_half_round

MIN_CONFIDENCE = 0.5      # the model's "findable" score for a keypoint to be used
RANSAC_PX = 8.0           # a keypoint further than this from the candidate fit votes against it
RANSAC_ROUNDS = 300
MIN_INLIERS = 6           # 12 equations for 8 unknowns, as for imported labels
MIN_SPREAD_M2 = 400.0     # inliers must cover more ground than one goal area (173 m2)
# Probe pixels, as fractions of width and height: low in the picture, where every view shows ground.
PROBES = np.array([[0.25, 0.6], [0.75, 0.6], [0.25, 0.92], [0.75, 0.92]])
JUMP_M = 8.0              # probes moving further than this (median) between fits is a jump
MAX_GAP_S = 2.0           # longest gap bridged by interpolating between two agreeing fits


@dataclass
class GroundFit:
    """A camera's ground at one moment: homography maps ground metres to pixels (None: no ground).
    source is "fit" (from this frame's keypoints), "interpolated" (from neighbouring fits) or "none";
    refined, that a fit was then moved onto the frame's painted lines (ground.refine). keypoints are the
    (ground, image) points a fit agreed with, for refining; not stored."""
    homography: np.ndarray | None
    source: str
    inliers: int = 0
    rms_px: float | None = None
    problem: str | None = None
    refined: bool = False
    keypoints: tuple | None = field(default=None, repr=False)


def in_ground_names(points: np.ndarray, names: list[str], angle: str) -> np.ndarray:
    """The model's keypoints (n, 3: x, y, confidence) in schema order under their true names. Views in
    NAMED_FROM_BEHIND_L_GOAL are trained named as if seen from behind the L goal; turn them back."""
    if angle not in NAMED_FROM_BEHIND_L_GOAL:
        return points
    return points[[names.index(turn_half_round(name)) for name in names]]


def fit_frame(points: np.ndarray, ground_xy: np.ndarray, width: int, height: int,
              rng: np.random.Generator | None = None) -> GroundFit:
    """Fit one frame's ground from its keypoints (n, 3: x, y, confidence; row i is ground_xy[i])."""
    rng = rng or np.random.default_rng(0)
    usable = np.flatnonzero((points[:, 2] >= MIN_CONFIDENCE) & (points[:, 0] >= 0) & (points[:, 0] < width)
                            & (points[:, 1] >= 0) & (points[:, 1] < height))
    if len(usable) < MIN_INLIERS:
        return GroundFit(None, "none", problem=f"{len(usable)} confident keypoints in view; needs {MIN_INLIERS}")
    ground, image = ground_xy[usable], points[usable, :2]

    best = np.zeros(len(usable), dtype=bool)
    for _ in range(RANSAC_ROUNDS):
        sample = rng.choice(len(usable), size=4, replace=False)
        # A near-degenerate sample can give a fit with h33 ~ 0 (division warnings); it simply loses the vote.
        with np.errstate(divide="ignore", invalid="ignore"):
            try:
                candidate = fit_homography(ground[sample], image[sample])
            except ValueError:  # degenerate sample (three on one line)
                continue
            if not np.isfinite(candidate).all() or is_mirrored(candidate, ground[sample]):
                continue
            agree = reprojection_errors(candidate, ground, image) < RANSAC_PX
        if agree.sum() > best.sum():
            best = agree
    if best.sum() < MIN_INLIERS:
        return GroundFit(None, "none", inliers=int(best.sum()), problem="keypoints don't agree on one ground")

    homography = fit_homography(ground[best], image[best])
    rms = float(np.sqrt(np.mean(reprojection_errors(homography, ground[best], image[best]) ** 2)))
    extent = ground[best].max(axis=0) - ground[best].min(axis=0)
    problem = None
    if is_mirrored(homography, ground[best]):
        problem = "mirrored"
    elif extent[0] * extent[1] < MIN_SPREAD_M2:
        problem = "keypoints cover too little ground"
    elif rms > HOLD_BACK_RMS_PX:
        problem = f"fit RMS {rms:.1f} px"
    if problem:
        return GroundFit(None, "none", inliers=int(best.sum()), rms_px=round(rms, 2), problem=problem)
    return GroundFit(homography, "fit", inliers=int(best.sum()), rms_px=round(rms, 2), keypoints=(ground[best], image[best]))


def probe_ground(homography: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """Where the probe pixels land on the ground (4, 2), or None if any is above the horizon."""
    ground, in_front = project(np.linalg.inv(homography), PROBES * [width, height])
    return ground if in_front.all() else None


def _apart_m(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(a - b, axis=1)))


def correct_track(times: list[float], fits: list[GroundFit], width: int, height: int) -> list[GroundFit]:
    """One camera's fits in time order, with jumps dropped and short gaps filled (see module doc)."""
    probes = [probe_ground(fit.homography, width, height) if fit.homography is not None else None for fit in fits]
    corrected = list(fits)

    # Drop a fit that jumps away from both neighbours while they agree with each other.
    for i in range(1, len(fits) - 1):
        before, here, after = probes[i - 1], probes[i], probes[i + 1]
        if before is None or here is None or after is None or times[i + 1] - times[i - 1] > MAX_GAP_S:
            continue
        share = (times[i] - times[i - 1]) / (times[i + 1] - times[i - 1])
        expected = (1 - share) * before + share * after
        if _apart_m(before, after) < JUMP_M and _apart_m(here, expected) > JUMP_M:
            corrected[i] = GroundFit(None, "none", fits[i].inliers, fits[i].rms_px, "jumps away from neighbouring frames")
    probes = [probes[i] if corrected[i].homography is not None else None for i in range(len(fits))]

    # Fill short gaps between two agreeing fits.
    known = [i for i, probe in enumerate(probes) if probe is not None]
    pixels = PROBES * [width, height]
    for left, right in pairwise(known):
        if right - left < 2 or times[right] - times[left] > MAX_GAP_S or _apart_m(probes[left], probes[right]) > JUMP_M:
            continue
        for i in range(left + 1, right):
            share = (times[i] - times[left]) / (times[right] - times[left])
            ground = (1 - share) * probes[left] + share * probes[right]
            corrected[i] = GroundFit(fit_homography(ground, pixels), "interpolated", problem=fits[i].problem)
    return corrected


class GroundTimeline:
    """A camera's stored ground at any moment between its sampled ones (tracking runs at more frames a
    second than the ground tracks). Between two moments with a ground, at most MAX_GAP_S apart, the
    ground is interpolated through their probes, as correct_track fills gaps; elsewhere, only a
    moment within NEAREST_S of a stored ground gets it."""

    NEAREST_S = 0.25

    def __init__(self, times: list[float], homographies: list[np.ndarray | None], width: int, height: int):
        known = [(t, h) for t, h in zip(times, homographies) if h is not None]
        self.times = np.array([t for t, _ in known])
        self.homographies = [h for _, h in known]
        self.probes = [probe_ground(h, width, height) for h in self.homographies]
        self.pixels = PROBES * [width, height]

    def at(self, t: float) -> np.ndarray | None:
        """Homography (ground metres -> pixels) at time t, or None if the camera has no ground then."""
        if not len(self.times):
            return None
        after = int(np.searchsorted(self.times, t))
        before = after - 1
        if 0 <= before and after < len(self.times) and self.times[after] - self.times[before] <= MAX_GAP_S \
                and self.probes[before] is not None and self.probes[after] is not None:
            share = (t - self.times[before]) / (self.times[after] - self.times[before])
            return fit_homography((1 - share) * self.probes[before] + share * self.probes[after], self.pixels)
        nearest = int(np.argmin(np.abs(self.times - t)))
        return self.homographies[nearest] if abs(self.times[nearest] - t) <= self.NEAREST_S else None
