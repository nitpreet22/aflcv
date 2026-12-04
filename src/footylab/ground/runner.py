"""Build ground tracks: run the keypoint model over each camera's video and store the corrected fits
in the `ground_tracks` table, on the match video's aligned clock (see videos.angle_offset_s)."""

from __future__ import annotations

import subprocess
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np

from footylab import sync, videos
from footylab.ground.refine import refine_homography
from footylab.ground.track import GroundFit, correct_track, fit_frame, in_ground_names
from footylab.keypoints.frames import venue_dimensions
from footylab.keypoints.geometry import project
from footylab.keypoints.schema import ground_keypoints
from footylab.media import find_ffmpeg
from footylab.warehouse import MissingDataError, require_tables

# The broadcast cuts between cameras and zooms in too far for ground markings; the other three,
# synced, give the ground (owner decision, 2026-11-24).
TRACK_ANGLES = ("side", "behind_left", "behind_right")

# Fits refined against the frame's painted lines (ground.refine), with their keypoints as anchors. On 27
# held-out labelled frames this took the median ground error behind the L goal from 1.79 to 0.72 m and behind
# the R goal from 2.09 to 0.80 m, no frame worse; on the side camera, which sees only a few line segments, it
# didn't help (1.50 to 1.56 m, 5 of 13 frames worse), so the side camera keeps its keypoint fit.
REFINE_ANGLES = ("behind_left", "behind_right")

Predictor = Callable[[np.ndarray], "np.ndarray | None"]  # BGR frame -> (40, 3) keypoints, or None


def _create_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS ground_tracks (
            match_id BIGINT, angle VARCHAR,
            video_s DOUBLE,          -- match video time (aligned clock); this angle's file time adds angle_offset_s
            homography DOUBLE[],     -- 9 values, row-major: ground metres -> this angle's pixels; NULL without ground
            source VARCHAR,          -- fit, interpolated or none
            inliers INTEGER, rms_px DOUBLE, problem VARCHAR,
            refined BOOLEAN,         -- a fit moved onto the frame's painted lines (ground.refine)
            PRIMARY KEY (match_id, angle, video_s)
        )
        """
    )
    con.execute("ALTER TABLE ground_tracks ADD COLUMN IF NOT EXISTS refined BOOLEAN")  # older tables


def read_frames(path: Path, start_s: float, end_s: float, fps: float, width: int, height: int
                ) -> Iterator[tuple[float, np.ndarray]]:
    """(file time, BGR frame) every 1/fps seconds from start_s to end_s, decoded by ffmpeg."""
    command = [find_ffmpeg(), "-hide_banner", "-v", "error", "-ss", f"{start_s:.3f}", "-i", str(path),
               "-t", f"{end_s - start_s:.3f}", "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    frame_bytes = width * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        index = 0
        while len(chunk := process.stdout.read(frame_bytes)) == frame_bytes:
            yield round(start_s + index / fps, 3), np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
            index += 1


def centre_bounce_windows(con: duckdb.DuckDBPyConnection, match_id: int, before_s: float = 2.0,
                          after_s: float = 8.0) -> list[dict]:
    """A window of match video around every centre bounce (from the transactions, through the sync
    offsets): short, comparable moments across the match for checking the tracks by eye."""
    offsets = sync.period_offsets(con, match_id)
    windows = []
    for period, bounces in sorted(sync.centre_bounce_times(con, match_id).items()):
        for period_secs in bounces:
            bounce_s = period_secs + offsets[period]
            minutes, seconds = divmod(round(period_secs), 60)
            windows.append({"label": f"CB {len(windows) + 1} Q{period} {minutes}:{seconds:02d}",
                            "start_s": round(bounce_s - before_s, 2), "end_s": round(bounce_s + after_s, 2)})
    return windows


def prepare(con: duckdb.DuckDBPyConnection, match_id: int, angles: tuple[str, ...] = TRACK_ANGLES) -> dict:
    """What a calibration needs from the database (videos, ground size), read up front so the long
    model run holds no database connection."""
    registered = videos.match_videos(con, match_id)
    missing = [angle for angle in angles if angle not in registered]
    if missing:
        raise MissingDataError(f"No video registered for {missing}; registered: {sorted(registered)}.")
    _, length_m, width_m = venue_dimensions(con, match_id)
    schema = ground_keypoints(length_m, width_m)
    return {"match_id": match_id, "videos": {angle: registered[angle] for angle in angles},
            "names": [p.name for p in schema], "ground_xy": np.array([[p.x, p.y] for p in schema]),
            "length_m": length_m, "width_m": width_m}


def track_camera(plan: dict, angle: str, start_s: float, end_s: float, predict: Predictor, fps: float = 2.0,
                 progress: Callable[[str], None] | None = None) -> tuple[list[float], list[GroundFit]]:
    """One camera's corrected ground track from start_s to end_s (match video seconds): times and fits."""
    video = plan["videos"][angle]
    width, height, offset = video["width"], video["height"], video["angle_offset_s"]
    times, fits = [], []
    for file_s, image in read_frames(Path(video["path"]), start_s + offset, end_s + offset, fps, width, height):
        points = predict(image)
        fit = (GroundFit(None, "none", problem="no ground detected") if points is None
               else fit_frame(in_ground_names(points, plan["names"], angle), plan["ground_xy"], width, height))
        if angle in REFINE_ANGLES and fit.homography is not None:
            refinement = refine_homography(image, fit.homography, plan["length_m"], plan["width_m"], fit.keypoints)
            fit = replace(fit, homography=refinement.homography, refined=refinement.refined)
        times.append(round(file_s - offset, 3))
        fits.append(fit)
        if progress and len(fits) % 50 == 0:
            progress(f"{angle}: {len(fits)} frames, up to {times[-1]:.0f} s")
    return times, correct_track(times, fits, width, height)


def save_track(con: duckdb.DuckDBPyConnection, match_id: int, angle: str, start_s: float, end_s: float,
               times: list[float], track: list[GroundFit]) -> dict:
    """Store one camera's track for the window (replacing what was there); return its summary."""
    _create_table(con)
    con.execute("DELETE FROM ground_tracks WHERE match_id = ? AND angle = ? AND video_s BETWEEN ? AND ?",
                [match_id, angle, start_s, end_s])
    con.executemany(
        "INSERT INTO ground_tracks (match_id, angle, video_s, homography, source, inliers, rms_px, problem, refined) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [[match_id, angle, t, None if fit.homography is None else fit.homography.ravel().tolist(), fit.source,
          fit.inliers, fit.rms_px, fit.problem, fit.refined] for t, fit in zip(times, track)],
    )
    return _summarise(track)


def tracked_angles(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> set[str]:
    """Angles that already have a stored track inside the window."""
    if "ground_tracks" not in {row[0] for row in con.execute("SHOW TABLES").fetchall()}:
        return set()
    rows = con.execute("SELECT DISTINCT angle FROM ground_tracks WHERE match_id = ? AND video_s BETWEEN ? AND ?",
                       [match_id, start_s, end_s]).fetchall()
    return {row[0] for row in rows}


def calibrate(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float, predict: Predictor,
              fps: float = 2.0, angles: tuple[str, ...] = TRACK_ANGLES,
              progress: Callable[[str], None] | None = None) -> dict:
    """Fit, correct and store each angle's ground from start_s to end_s (match video seconds) on one
    connection. Re-running a window replaces its rows. Returns a summary per angle. (The CLI runs the
    same steps without holding the database open during the model run.)"""
    plan = prepare(con, match_id, angles)
    return {angle: save_track(con, match_id, angle, start_s, end_s,
                              *track_camera(plan, angle, start_s, end_s, predict, fps, progress))
            for angle in angles}


def _summarise(track: list[GroundFit]) -> dict:
    sources = Counter(fit.source for fit in track)
    rms = [fit.rms_px for fit in track if fit.source == "fit"]
    problems = Counter(fit.problem for fit in track if fit.source == "none" and fit.problem)
    return {"frames": len(track), "fit": sources["fit"], "refined": sum(fit.refined for fit in track),
            "interpolated": sources["interpolated"], "none": sources["none"],
            "fit_rms_px_median": round(float(np.median(rms)), 2) if rms else None,
            "why_none": dict(problems.most_common(3))}


def ground_at(con: duckdb.DuckDBPyConnection, match_id: int, angle: str, video_s: float,
              tolerance_s: float = 0.5) -> tuple[np.ndarray | None, dict]:
    """The stored ground nearest video_s for an angle: (homography or None, its row)."""
    require_tables(con, "ground_tracks")
    row = con.execute(
        "SELECT video_s, homography, source, rms_px, problem FROM ground_tracks WHERE match_id = ? AND angle = ? "
        "AND abs(video_s - ?) <= ? ORDER BY abs(video_s - ?) LIMIT 1",
        [match_id, angle, video_s, tolerance_s, video_s],
    ).fetchone()
    if row is None:
        raise MissingDataError(f"No ground track for {angle} near {video_s:.1f} s; run `footylab ground calibrate`.")
    info = dict(zip(("video_s", "homography", "source", "rms_px", "problem"), row))
    homography = None if row[1] is None else np.array(row[1]).reshape(3, 3)
    return homography, {key: value for key, value in info.items() if key != "homography"}


def pixel_to_ground(homography: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Ground metres (x towards the R goal, y towards the far wing) of a pixel on the ground."""
    ground, _ = project(np.linalg.inv(homography), [[x, y]])
    return round(float(ground[0, 0]), 2), round(float(ground[0, 1]), 2)
