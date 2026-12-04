"""A full-size annotated clip of one camera: the keypoint model's raw output and the ground fitted
from it, frame by frame, to watch how the detector behaves on a moment of the match.

Each frame shows every keypoint the model returns: confident ones (score >= MIN_CONFIDENCE) as
named dots, green where the frame's ground fit agrees with them and red where RANSAC voted them
out; less confident guesses as small grey dots. The ground drawn over it is this clip's own track
(fit_frame on every frame, then correct_track): pink fitted, orange interpolated, and a red caption
when there is no ground. Needs OpenCV (the cv extra) for drawing.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from footylab.ground.runner import Predictor, read_frames
from footylab.ground.track import MIN_CONFIDENCE, RANSAC_PX, GroundFit, correct_track, fit_frame, in_ground_names
from footylab.keypoints.geometry import project, reprojection_errors
from footylab.media import find_ffmpeg

TEMPLATE_COLOURS = {"fit": (210, 95, 255), "interpolated": (0, 165, 255)}  # BGR: pink, orange
AGREES, VOTED_OUT, UNSURE = (80, 220, 80), (60, 60, 255), (170, 170, 170)  # BGR: green, red, grey


def _short(name: str) -> str:
    """A compact label for a keypoint name, e.g. centre_square_near_L -> csq near L."""
    return (name.replace("centre_square_side", "csq side").replace("centre_square", "csq")
            .replace("centre_circle", "circle").replace("behind_post", "bpost").replace("goal_post", "gpost")
            .replace("goal_line_middle", "gline").replace("arc_boundary", "arc bdy").replace("_", " "))


def _draw_frame(image: np.ndarray, points: np.ndarray | None, fit: GroundFit, names: list[str],
                ground_xy: np.ndarray, lines, caption: str) -> np.ndarray:
    import cv2

    picture = image.copy()
    if fit.homography is not None:
        for line in lines:
            pixels, in_front = project(fit.homography, line.points)
            pixels = pixels[in_front & (np.abs(pixels) < 1e5).all(axis=1)]
            if len(pixels) > 1:
                cv2.polylines(picture, [np.round(pixels).astype(np.int32)], False, TEMPLATE_COLOURS[fit.source], 2,
                              cv2.LINE_AA)
    if points is not None:
        confident = points[:, 2] >= MIN_CONFIDENCE
        agrees = np.zeros(len(points), dtype=bool)
        if fit.homography is not None and fit.source == "fit":
            agrees = reprojection_errors(fit.homography, ground_xy, points[:, :2]) < RANSAC_PX
        for index, (x, y, score) in enumerate(points):
            centre = (int(np.rint(x)), int(np.rint(y)))
            if not confident[index]:
                cv2.circle(picture, centre, 4, UNSURE, -1, cv2.LINE_AA)
                continue
            colour = AGREES if agrees[index] or fit.source != "fit" else VOTED_OUT
            cv2.circle(picture, centre, 9, colour, -1 if agrees[index] else 3, cv2.LINE_AA)
            text = f"{_short(names[index])} {score:.2f}"
            cv2.putText(picture, text, (centre[0] + 11, centre[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(picture, text, (centre[0] + 11, centre[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    cv2.rectangle(picture, (0, 0), (picture.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(picture, caption, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (80, 80, 255) if fit.homography is None else (255, 255, 255), 2, cv2.LINE_AA)
    return picture


def render_clip(video: dict, angle: str, start_s: float, end_s: float, predict: Predictor, names: list[str],
                ground_xy: np.ndarray, lines, out_path: Path, fps: float = 5.0, label: str = "",
                zero_s: float | None = None) -> dict:
    """Write one camera's annotated clip for start_s..end_s (match video seconds), played in real time.
    Captions count seconds from zero_s (e.g. the bounce; default start_s)."""
    zero_s = start_s if zero_s is None else zero_s
    width, height, offset = video["width"], video["height"], video["angle_offset_s"]
    frames, all_points, fits, times = [], [], [], []
    for file_s, image in read_frames(Path(video["path"]), start_s + offset, end_s + offset, fps, width, height):
        raw = predict(image)
        points = None if raw is None else in_ground_names(raw, names, angle)
        frames.append(image)
        all_points.append(points)
        fits.append(GroundFit(None, "none", problem="no ground detected") if points is None
                    else fit_frame(points, ground_xy, width, height))
        times.append(file_s - offset)
    track = correct_track(times, fits, width, height)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [find_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "23", str(out_path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for image, points, fit, raw_fit, t in zip(frames, all_points, track, fits, times):
            confident = 0 if points is None else int((points[:, 2] >= MIN_CONFIDENCE).sum())
            if fit.homography is None:
                state = f"no ground: {fit.problem}"
            elif fit.source == "fit":
                state = f"fit {fit.rms_px:.1f} px, {fit.inliers}/{confident} keypoints agree"
            else:
                state = f"interpolated ({raw_fit.problem})"
            caption = f"{label}  {angle}  {t - zero_s:+.1f}s   {confident} confident keypoints   {state}"
            encoder.stdin.write(_draw_frame(image, points, fit, names, ground_xy, lines, caption).tobytes())
        encoder.stdin.close()
    sources = [fit.source for fit in track]
    return {"angle": angle, "out": str(out_path), "frames": len(track), "fit": sources.count("fit"),
            "interpolated": sources.count("interpolated"), "none": sources.count("none")}
