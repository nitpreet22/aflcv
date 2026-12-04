"""Pick and extract still frames from each camera angle for keypoint labelling.

Frames are spread evenly over playing time (quarter breaks excluded, using the sync offsets):
the playing time is cut into equal slices per angle and one random moment is taken from each,
so a batch covers every quarter and both ends without bunching. The output folder holds the
JPEG frames, `frames.json` (where each frame came from) and `schema.json` (the ground keypoints
for this venue), which is everything the labelling page needs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import duckdb

from footylab import sync, videos
from footylab.keypoints.schema import schema_document
from footylab.media import run_ffmpeg
from footylab.warehouse import MissingDataError

JPEG_QUALITY = 3  # ffmpeg -q:v, 2 (best) to 31


def venue_dimensions(con: duckdb.DuckDBPyConnection, match_id: int) -> tuple[str, float, float]:
    row = con.execute(
        "SELECT any_value(venue_name), any_value(venue_length), any_value(venue_width) FROM events WHERE match_id = ?",
        [match_id],
    ).fetchone()
    if row is None or row[1] is None:
        raise MissingDataError(f"Match {match_id} has no venue dimensions in events; load its transactions first.")
    return row[0], float(row[1]), float(row[2])


def playing_windows(con: duckdb.DuckDBPyConnection, match_id: int) -> list[tuple[int, float, float]]:
    """(period, first video second, last video second) of each quarter's play."""
    offsets = sync.period_offsets(con, match_id)
    lengths = dict(con.execute(
        "SELECT period, max(period_secs) FROM events WHERE match_id = ? GROUP BY period", [match_id]
    ).fetchall())
    return [(period, offsets[period], offsets[period] + lengths[period]) for period in sorted(offsets) if period in lengths]


def stratified_times(windows: list[tuple[int, float, float]], count: int, rng: random.Random) -> list[tuple[int, float]]:
    """`count` (period, seconds into the period) picks, one at random inside each equal slice of playing time."""
    total = sum(end - start for _, start, end in windows)
    picks = []
    for slice_index in range(count):
        target = (slice_index + rng.random()) * total / count  # seconds into the concatenated play
        for period, start, end in windows:
            if target <= end - start:
                picks.append((period, target))
                break
            target -= end - start
    return picks


def frame_id(angle: str, video_s: float) -> str:
    return f"{angle}-{video_s:08.2f}"


def extract_frames(
    con: duckdb.DuckDBPyConnection,
    match_id: int,
    per_angle: int,
    out_dir: Path,
    angles: list[str] | None = None,
    seed: int = 0,
) -> dict:
    """Extract `per_angle` frames from each angle into out_dir; return a summary."""
    registered = videos.match_videos(con, match_id)
    chosen = angles or list(registered)
    unknown = [angle for angle in chosen if angle not in registered]
    if unknown:
        raise ValueError(f"No video registered for {unknown}; registered: {sorted(registered)}.")
    venue, length, width = venue_dimensions(con, match_id)
    windows = playing_windows(con, match_id)
    offsets = sync.period_offsets(con, match_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for angle in chosen:
        video = registered[angle]
        rng = random.Random(f"{seed}-{match_id}-{angle}")  # same picks per angle whatever else is chosen
        for period, period_secs in stratified_times(windows, per_angle, rng):
            video_s = round(period_secs + offsets[period] + video["angle_offset_s"], 2)
            identifier = frame_id(angle, video_s)
            file_name = f"{identifier}.jpg"
            if not (out_dir / file_name).exists():
                run_ffmpeg(["-ss", f"{video_s:.3f}", "-i", video["path"], "-frames:v", "1",
                            "-q:v", str(JPEG_QUALITY), str(out_dir / file_name)])
            frames.append({
                "id": identifier, "file": file_name, "angle": angle, "video_s": video_s, "period": period,
                "period_secs": round(period_secs, 1),
                "width": video["width"], "height": video["height"],
            })

    manifest = {"match_id": match_id, "venue": venue, "length_m": length, "width_m": width, "frames": frames}
    (out_dir / "frames.json").write_text(json.dumps(manifest, indent=1))
    (out_dir / "schema.json").write_text(json.dumps(schema_document(length, width, venue)))
    return {
        "out_dir": str(out_dir), "match_id": match_id, "venue": f"{venue} ({length:g} x {width:g} m)",
        "frames": len(frames), "per_angle": {angle: sum(f["angle"] == angle for f in frames) for angle in chosen},
    }
