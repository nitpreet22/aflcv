"""A review video of the ground tracks: the cameras side by side at the same synced moments, each with
its stored ground drawn on (pink: fitted from that frame, orange: interpolated from neighbours,
red caption: no ground and why). Needs OpenCV (the cv extra) for drawing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import duckdb
import numpy as np

from footylab import videos
from footylab.ground.runner import TRACK_ANGLES, read_frames
from footylab.keypoints.frames import venue_dimensions
from footylab.keypoints.geometry import project
from footylab.keypoints.schema import ground_lines
from footylab.media import find_ffmpeg
from footylab.warehouse import require_tables

TILE = (640, 360)  # each camera's picture in the review video
COLOURS = {"fit": (210, 95, 255), "interpolated": (0, 165, 255)}  # BGR: pink, orange


def _track_rows(con, match_id: int, angle: str, start_s: float, end_s: float) -> list[dict]:
    rows = con.execute(
        "SELECT video_s, homography, source, rms_px, problem FROM ground_tracks "
        "WHERE match_id = ? AND angle = ? AND video_s BETWEEN ? AND ? ORDER BY video_s",
        [match_id, angle, start_s - 1, end_s + 1],
    ).fetchall()
    return [dict(zip(("video_s", "homography", "source", "rms_px", "problem"), row)) for row in rows]


def _nearest(rows: list[dict], video_s: float, tolerance_s: float) -> dict | None:
    """The stored moment nearest video_s, if one is within tolerance_s."""
    if not rows:
        return None
    best = min(rows, key=lambda row: abs(row["video_s"] - video_s))
    return best if abs(best["video_s"] - video_s) <= tolerance_s else None


def _draw(image: np.ndarray, row: dict | None, lines, label: str) -> np.ndarray:
    import cv2

    picture = image.copy()
    if row and row["homography"] is not None:
        homography = np.array(row["homography"]).reshape(3, 3)
        for line in lines:
            pixels, in_front = project(homography, line.points)
            pixels = pixels[in_front & (np.abs(pixels) < 1e5).all(axis=1)]
            if len(pixels) > 1:
                cv2.polylines(picture, [np.round(pixels).astype(np.int32)], False, COLOURS[row["source"]], 3, cv2.LINE_AA)
        caption = f"{label}  {row['source']}" + (f"  {row['rms_px']:.1f} px" if row["rms_px"] is not None else "")
        colour = (255, 255, 255)
    else:
        caption = f"{label}  no ground: {row['problem'] if row else 'not calibrated'}"
        colour = (80, 80, 255)
    tile = cv2.resize(picture, TILE, interpolation=cv2.INTER_AREA)
    cv2.putText(tile, caption, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(tile, caption, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
    return tile


def render(con: duckdb.DuckDBPyConnection, match_id: int, windows: list[dict], out_path: Path,
           fps: float = 2.0, angles: tuple[str, ...] = TRACK_ANGLES, playback_fps: float = 4.0) -> dict:
    """Write one review video playing each window ({label, start_s, end_s} in match video seconds) in
    turn, at the tracks' sampling rate."""
    require_tables(con, "ground_tracks")
    registered = videos.match_videos(con, match_id)
    _, length_m, width_m = venue_dimensions(con, match_id)
    lines = ground_lines(length_m, width_m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = TILE[0] * len(angles), TILE[1]
    command = [find_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(playback_fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               str(out_path)]
    written = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for window in windows:
            streams = []
            for angle in angles:
                video = registered[angle]
                offset = video["angle_offset_s"]
                frames = read_frames(Path(video["path"]), window["start_s"] + offset, window["end_s"] + offset, fps,
                                     video["width"], video["height"])
                streams.append((angle, offset, frames,
                                _track_rows(con, match_id, angle, window["start_s"], window["end_s"])))
            for moments in zip(*(frames for _, _, frames, _ in streams)):
                tiles = []
                for (angle, offset, _, rows), (file_s, image) in zip(streams, moments):
                    video_s = round(file_s - offset, 2)
                    label = f"{window['label']}  {angle}" if window.get("label") else f"{angle} {video_s:.1f}s"
                    tiles.append(_draw(image, _nearest(rows, video_s, 0.5 / fps), lines, label))
                encoder.stdin.write(np.hstack(tiles).tobytes())
                written += 1
        encoder.stdin.close()
    return {"out": str(out_path), "frames": written, "windows": len(windows), "angles": list(angles)}
