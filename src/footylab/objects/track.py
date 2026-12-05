"""Track one camera's players, umpires and ball over a window of the match and place them on the ground.

Players and umpires are tracked with BoT-SORT (roboflow/trackers, Apache 2.0), which compensates
for the camera's own pan and zoom. Detections the tracker hasn't confirmed yet are kept without a
track id. The ball is not tracked yet: each frame keeps its most confident ball.

Ground position: where a player stands is the bottom middle of the box, mapped through the camera's
ground at that moment (GroundTimeline, interpolated between the stored ground track). For the ball
the box centre is mapped the same way, which is its ground position only while it is on the ground;
in the air it needs two cameras.

Each person's colour descriptor is recorded too (objects.team.person_colour); objects.team names their
team from it later (save_teams).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable

import duckdb
import numpy as np

from footylab.ground.track import GroundTimeline
from footylab.keypoints.geometry import project
from footylab.objects.team import person_colour
from footylab.warehouse import require_tables

TRACK_START_SCORE = 0.45  # distant players often score 0.4-0.7; the tracker's default (0.6-0.7) leaves them untracked


def _create_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS object_tracks (
            match_id BIGINT, angle VARCHAR,
            video_s DOUBLE,              -- match video time (aligned clock)
            role VARCHAR,                -- player, umpire or ball
            track_id INTEGER,            -- per angle and window; NULL until the tracker confirms it (and for the ball)
            confidence DOUBLE,
            x1 DOUBLE, y1 DOUBLE, x2 DOUBLE, y2 DOUBLE,   -- box in this angle's full-size pixels
            ground_x DOUBLE, ground_y DOUBLE,            -- metres; NULL when the camera has no ground then
            colour FLOAT[],              -- objects.team.person_colour; NULL for the ball
            team VARCHAR,                -- a squad name or 'umpire' (objects.team, save_teams); NULL until then
            team_confidence DOUBLE       -- the classifier's probability for that team
        )
        """
    )
    for column, kind in (("colour", "FLOAT[]"), ("team", "VARCHAR"), ("team_confidence", "DOUBLE")):
        con.execute(f"ALTER TABLE object_tracks ADD COLUMN IF NOT EXISTS {column} {kind}")  # older tables


def anchor_point(box: np.ndarray, role: str) -> tuple[float, float]:
    """The pixel that stands for an object on the ground: a person's feet, the ball's centre."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, y2) if role != "ball" else ((x1 + x2) / 2, (y1 + y2) / 2)


def _on_ground(homography: np.ndarray | None, pixel: tuple[float, float]) -> tuple[float | None, float | None]:
    if homography is None:
        return None, None
    ground, in_front = project(np.linalg.inv(homography), [pixel])
    if not in_front[0]:
        return None, None
    return round(float(ground[0, 0]), 2), round(float(ground[0, 1]), 2)


def track_camera(frames: Iterable[tuple[float, np.ndarray]], detect: Callable, timeline: GroundTimeline,
                 fps: float) -> list[dict]:
    """Rows for every detection in frames ((match video time, BGR image)), tracked and on the ground."""
    from trackers import BoTSORTTracker

    tracker = BoTSORTTracker(frame_rate=fps, lost_track_buffer=int(2 * fps), track_activation_threshold=TRACK_START_SCORE,
                             high_conf_det_threshold=TRACK_START_SCORE)
    rows = []
    for t, image in frames:
        detections = detect(image)
        homography = timeline.at(t)
        people = tracker.update(detections[detections.data["role"] != "ball"], frame=image)
        balls = detections[detections.data["role"] == "ball"]
        if len(balls):
            balls = balls[[int(np.argmax(balls.confidence))]]
        for found, tracked in ((people, True), (balls, False)):
            for index in range(len(found)):
                box, role = found.xyxy[index], str(found.data["role"][index])
                track_id = int(found.tracker_id[index]) if tracked and found.tracker_id[index] >= 0 else None
                ground_x, ground_y = _on_ground(homography, anchor_point(box, role))
                rows.append({"video_s": round(t, 3), "role": role, "track_id": track_id,
                             "confidence": round(float(found.confidence[index]), 3),
                             "box": [round(float(v), 1) for v in box], "ground_x": ground_x, "ground_y": ground_y,
                             "colour": person_colour(image, box) if role != "ball" else None})
    return rows


def load_timeline(con: duckdb.DuckDBPyConnection, match_id: int, angle: str, start_s: float, end_s: float,
                  width: int, height: int) -> GroundTimeline:
    """The camera's stored ground track around the window (empty if it was never calibrated there)."""
    if "ground_tracks" not in {row[0] for row in con.execute("SHOW TABLES").fetchall()}:
        return GroundTimeline([], [], width, height)
    rows = con.execute("SELECT video_s, homography FROM ground_tracks WHERE match_id = ? AND angle = ? "
                       "AND video_s BETWEEN ? AND ? ORDER BY video_s", [match_id, angle, start_s - 2, end_s + 2]).fetchall()
    return GroundTimeline([row[0] for row in rows],
                          [None if row[1] is None else np.array(row[1]).reshape(3, 3) for row in rows], width, height)


def ground_positions(rows: list[dict], timeline: GroundTimeline) -> list[tuple[float | None, float | None]]:
    """Each row's ground position (as track_camera places it) through the camera's ground track: for one
    camera's rows, e.g. after the ground track was recalibrated (reproject)."""
    homography_at: dict[float, np.ndarray | None] = {}
    positions = []
    for row in rows:
        t = row["video_s"]
        if t not in homography_at:
            homography_at[t] = timeline.at(t)
        box = np.array([row["x1"], row["y1"], row["x2"], row["y2"]])
        positions.append(_on_ground(homography_at[t], anchor_point(box, row["role"])))
    return positions


def reproject(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
              sizes: dict[str, tuple[int, int]]) -> dict:
    """Recompute the window's stored ground positions from the current ground tracks, without detecting again;
    sizes: frame (width, height) per camera. Returns how many rows each camera has on the ground now."""
    import pandas as pd

    require_tables(con, "object_tracks")
    summary = {}
    for angle, (width, height) in sizes.items():
        rows = [row for row in objects_in_window(con, match_id, start_s, end_s) if row["angle"] == angle]
        if not rows:
            continue
        positions = ground_positions(rows, load_timeline(con, match_id, angle, start_s, end_s, width, height))
        updates = pd.DataFrame([{"video_s": row["video_s"], "x1": row["x1"], "y1": row["y1"], "x2": row["x2"],
                                 "y2": row["y2"], "ground_x": gx, "ground_y": gy}
                                for row, (gx, gy) in zip(rows, positions)])
        con.register("reprojected", updates)
        con.execute(
            """
            UPDATE object_tracks AS o SET ground_x = r.ground_x, ground_y = r.ground_y
            FROM reprojected AS r
            WHERE o.match_id = ? AND o.angle = ? AND o.video_s = r.video_s
              AND o.x1 = r.x1 AND o.y1 = r.y1 AND o.x2 = r.x2 AND o.y2 = r.y2
            """, [match_id, angle])
        con.unregister("reprojected")
        summary[angle] = {"rows": len(rows), "on_ground": round(sum(gx is not None for gx, _ in positions) / len(rows), 2)}
    return summary


def save_objects(con: duckdb.DuckDBPyConnection, match_id: int, angle: str, start_s: float, end_s: float,
                 rows: list[dict]) -> dict:
    """Store one camera's objects for the window (replacing what was there); return a summary."""
    _create_table(con)
    con.execute("DELETE FROM object_tracks WHERE match_id = ? AND angle = ? AND video_s BETWEEN ? AND ?",
                [match_id, angle, start_s, end_s])
    con.executemany(
        "INSERT INTO object_tracks (match_id, angle, video_s, role, track_id, confidence, x1, y1, x2, y2, ground_x, "
        "ground_y, colour) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [[match_id, angle, row["video_s"], row["role"], row["track_id"], row["confidence"], *row["box"],
          row["ground_x"], row["ground_y"], row.get("colour")] for row in rows])
    frames = len({row["video_s"] for row in rows}) or 1
    people = [row for row in rows if row["role"] != "ball"]
    return {"detections": len(rows), "players_per_frame": round(sum(row["role"] == "player" for row in rows) / frames, 1),
            "tracks": len({row["track_id"] for row in people if row["track_id"] is not None}),
            "on_ground": round(sum(row["ground_x"] is not None for row in people) / max(len(people), 1), 2),
            "ball_frames": len({row["video_s"] for row in rows if row["role"] == "ball"})}


def objects_in_window(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> list[dict]:
    """Every stored object in the window, all angles, in time order."""
    require_tables(con, "object_tracks")
    cursor = con.execute("SELECT * FROM object_tracks WHERE match_id = ? AND video_s BETWEEN ? AND ? ORDER BY video_s",
                         [match_id, start_s, end_s])
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, values)) for values in cursor.fetchall()]


def save_teams(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float, rows: list[dict],
               teams: dict[int, tuple[str, float]]) -> dict:
    """Write objects.team's calls (row index -> (team, probability)) onto the window's stored rows, matched by
    camera, time and box, after clearing the window's earlier calls (a camera without a classifier now gets
    none); return the count per team."""
    import pandas as pd

    con.execute("UPDATE object_tracks SET team = NULL, team_confidence = NULL WHERE match_id = ? AND video_s BETWEEN ? AND ?",
                [match_id, start_s, end_s])
    if not teams:
        return {}

    calls = pd.DataFrame([{"angle": rows[i]["angle"], "video_s": rows[i]["video_s"], "x1": rows[i]["x1"],
                           "y1": rows[i]["y1"], "x2": rows[i]["x2"], "y2": rows[i]["y2"], "team": team,
                           "team_confidence": confidence} for i, (team, confidence) in teams.items()])
    con.register("team_calls", calls)
    con.execute(
        """
        UPDATE object_tracks AS o SET team = c.team, team_confidence = c.team_confidence
        FROM team_calls AS c
        WHERE o.match_id = ? AND o.angle = c.angle AND o.video_s = c.video_s
          AND o.x1 = c.x1 AND o.y1 = c.y1 AND o.x2 = c.x2 AND o.y2 = c.y2
        """, [match_id])
    con.unregister("team_calls")
    return dict(Counter(team for team, _ in teams.values()))


def save_ground_players(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
                        players: list[dict]) -> dict:
    """Store the window's merged, ground-tracked people (replacing what was there); return a summary."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS ground_players (
            match_id BIGINT, video_s DOUBLE,
            track_id INTEGER,          -- per window; NULL until the ground track is confirmed
            role VARCHAR,              -- player or umpire (most cameras' call)
            team VARCHAR,              -- squad name, most of the person's detections (objects.team); NULL if none
            x DOUBLE, y DOUBLE,        -- smoothed ground position, metres
            vx DOUBLE, vy DOUBLE,      -- velocity, metres a second
            cameras INTEGER,           -- how many cameras saw this person at this moment
            number VARCHAR             -- jersey number (objects.numbers), when the person's track has one
        )
        """
    )
    con.execute("ALTER TABLE ground_players ADD COLUMN IF NOT EXISTS team VARCHAR")  # tables made before teams
    con.execute("ALTER TABLE ground_players ADD COLUMN IF NOT EXISTS number VARCHAR")  # ... and before numbers
    con.execute("ALTER TABLE ground_players ALTER team TYPE VARCHAR")                 # teams were 0/1 before
    con.execute("DELETE FROM ground_players WHERE match_id = ? AND video_s BETWEEN ? AND ?", [match_id, start_s, end_s])
    con.executemany("INSERT INTO ground_players (match_id, video_s, track_id, role, team, x, y, vx, vy, cameras, number) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [[match_id, p["video_s"], p["track_id"], p["role"], p.get("team"), p["x"], p["y"], p["vx"], p["vy"],
                      p["cameras"], p["identity"][1] if p.get("identity") else None] for p in players])
    confirmed = [p for p in players if p["track_id"] is not None]
    moments = sorted({p["video_s"] for p in players})
    lengths = Counter(p["track_id"] for p in confirmed)
    return {"moments": len(moments), "tracks": len(lengths),
            "track_length_median": float(np.median(list(lengths.values()))) if lengths else 0.0,
            "people_per_moment": round(len(confirmed) / max(len(moments), 1), 1),
            "seen_by_2_plus": round(sum(p["cameras"] >= 2 for p in confirmed) / max(len(confirmed), 1), 2),
            "numbered": round(sum(p.get("identity") is not None for p in confirmed) / max(len(confirmed), 1), 2)}
