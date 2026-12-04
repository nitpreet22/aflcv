"""Which video files show which match from which camera angle (the `videos` table)."""

from __future__ import annotations

from pathlib import Path

import duckdb

from footylab.media import probe
from footylab.warehouse import MissingDataError, require_tables

# Club feeds: the broadcast, a wide side-on view, and one camera behind each goal.
ANGLES = ("broadcast", "side", "behind_left", "behind_right")


def _create_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS videos (
            match_id BIGINT, angle VARCHAR, path VARCHAR, duration_s DOUBLE, width INTEGER,
            height INTEGER, fps DOUBLE, has_audio BOOLEAN,
            angle_offset_s DOUBLE,  -- this file's time = match video time + angle_offset_s (0 for aligned exports)
            PRIMARY KEY (match_id, angle)
        )
        """
    )


def add_video(
    con: duckdb.DuckDBPyConnection, *, match_id: int, angle: str, path: Path, angle_offset_s: float = 0.0
) -> dict:
    """Register (or replace) the file for one match and angle, probing its duration and format."""
    if angle not in ANGLES:
        raise ValueError(f"Unknown angle '{angle}'. Valid: {', '.join(ANGLES)}")
    require_tables(con, "matches")
    if con.execute("SELECT count(*) FROM matches WHERE match_id = ?", [match_id]).fetchone()[0] == 0:
        raise MissingDataError(f"No match {match_id} in matches; see `footylab matches list`.")
    info = probe(path)
    _create_table(con)
    row = {
        "match_id": match_id, "angle": angle, "path": str(path.resolve()), "duration_s": info.duration_s,
        "width": info.width, "height": info.height, "fps": info.fps, "has_audio": info.has_audio,
        "angle_offset_s": angle_offset_s,
    }
    con.execute("DELETE FROM videos WHERE match_id = ? AND angle = ?", [match_id, angle])
    con.execute("INSERT INTO videos VALUES ($match_id, $angle, $path, $duration_s, $width, $height, $fps, $has_audio, $angle_offset_s)", row)
    return row


def match_videos(con: duckdb.DuckDBPyConnection, match_id: int) -> dict[str, dict]:
    """Registered videos for a match, keyed by angle in ANGLES order."""
    require_tables(con, "videos")
    cursor = con.execute("SELECT * FROM videos WHERE match_id = ?", [match_id])
    columns = [description[0] for description in cursor.description]
    by_angle = {row["angle"]: row for row in (dict(zip(columns, values)) for values in cursor.fetchall())}
    if not by_angle:
        raise MissingDataError(f"No videos registered for match {match_id}; run `footylab video add`.")
    return {angle: by_angle[angle] for angle in ANGLES if angle in by_angle}


def list_videos(con: duckdb.DuckDBPyConnection, match_id: int | None = None) -> list[dict]:
    require_tables(con, "videos")
    where, parameters = ("WHERE match_id = ?", [match_id]) if match_id is not None else ("", [])
    cursor = con.execute(f"SELECT * FROM videos {where} ORDER BY match_id, angle", parameters)
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, values)) for values in cursor.fetchall()]
