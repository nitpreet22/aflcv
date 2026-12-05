"""Player loads and heatmaps: each named player's running and where they played, from the camera tracks their
jersey number names (objects.numbers).

Naming: a camera's image track whose number is established (numbers.track_identities: MIN_VOTES confident reads,
on the line-up when one is loaded) gives that player's ground positions (object_tracks' ground_x / ground_y). A
player is often seen by more than one camera at once: per moment (0.1 s) their positions are averaged, and a
moment whose positions are more than CONFLICT_M apart (two tracks carrying one number in different places: a
misread, or a camera tracker passing its id to another player) is left out.

The transactions check the names: each one names the player in possession, and objects.contests places the ball on
its likely carrier. A camera track named for that player at that moment should be at the ball; a track that is
more than VETO_FAR_M from it more often than within VETO_NEAR_M loses its number (transaction_vetoes). On Melbourne
v GWS (round 1 2025), built from half the transactions and scored on the other half, this cut named moments more
than 15 m from the ball from 20% to 11% (within 5 m: 51% to 57%) on the tracks with a check, for 3.6% of named
detections. Most named tracks never meet a transaction, so the error elsewhere is likely nearer the 20%.

Each remaining moment is then placed
on the nearest fused player of the same team within SNAP_M (`footylab objects fuse`; moments with none are left
out), so a player's running is measured on the same paths as the team's (objects.shape). On Melbourne v GWS
(round 1 2025, side-camera numbers over 13 minutes of the first quarter) the camera positions were a median
1.3-1.6 m from a fused player, but their running came out about 15% higher (160 against 137 m per minute).

Coverage is partial: a player is placed only while a camera track carrying their number is alive, so every rate
comes with minutes_seen (and share_of_window, the share of the window's minutes). Running is shape.track_steps'
(1 s smoothing, steps faster than 10 m/s dropped) over each player's continuous stretches (a gap of more than
MAX_GAP_S splits them), per minute of those steps, and only for a player with MIN_RATE_MINUTES of them (less gives wild
rates). Compare players and quarters with each other rather than with GPS.

Heatmaps are turned so the player's team attacks up the image in every quarter (positions rotated half a turn in
the quarters it attacks -x), with the time spent in each place blurred over HEAT_SIGMA_M.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

from footylab.objects import contests, numbers, shape

CONFLICT_M = 8.0      # one player's positions further apart than this at one moment can't all be them
VETO_NEAR_M, VETO_FAR_M = 5.0, 15.0   # a named track this near / far from the ball when its player had it
SNAP_M = 4.0          # a named moment further than this from any fused player of the team is left out
MAX_GAP_S = 0.3       # a longer gap in a player's moments ends a continuous stretch
MIN_RATE_MINUTES = 1.0
HEAT_SIGMA_M = 4.0


def _quarter_windows(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> list[tuple]:
    """The window cut at the quarters' starts, so no camera track (tracked per quarter) is split between pieces."""
    starts = sorted(offset for _, offset in
                    con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    cuts = [start_s] + [s for s in starts if start_s < s < end_s] + [end_s]
    return list(zip(cuts[:-1], cuts[1:]))


def named_rows(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
               angles=numbers.ALL_ANGLES) -> list[dict]:
    """Detections placed on the ground whose camera track carries an established number: video_s, x, y, team and
    number (the identity's team, which is the detections' most common team for that number)."""
    roster = numbers.load_roster(con, match_id)
    placeholders = ", ".join("?" for _ in angles)
    named = []
    for piece_start, piece_end in _quarter_windows(con, match_id, start_s, end_s):
        reads = [r for r in numbers.load_reads(con, match_id, piece_start, piece_end) if r["angle"] in angles]
        if not reads:
            continue
        # only the tracks with enough confident reads can have a number: load just their detections
        rows = con.execute(
            f"""WITH voted AS (SELECT angle, track_id FROM number_reads
                               WHERE match_id = ? AND video_s BETWEEN ? AND ? AND probability >= ? AND angle IN ({placeholders})
                               GROUP BY angle, track_id HAVING count(*) >= ?)
                SELECT o.angle, o.video_s, o.track_id, o.role, o.team, o.ground_x, o.ground_y
                FROM object_tracks o JOIN voted v USING (angle, track_id)
                WHERE o.match_id = ? AND o.video_s BETWEEN ? AND ? AND o.role = 'player'""",
            [match_id, piece_start, piece_end, numbers.MIN_P, *angles, numbers.MIN_VOTES,
             match_id, piece_start, piece_end]).fetchall()
        keys = ("angle", "video_s", "track_id", "role", "team", "x", "y")
        rows = [dict(zip(keys, row)) for row in rows]
        identities = numbers.track_identities(rows, reads, roster)
        vetoed = transaction_vetoes(con, match_id, rows, identities, piece_start, piece_end)
        for row, identity in zip(rows, identities):
            if identity is not None and row["x"] is not None and (row["angle"], row["track_id"]) not in vetoed:
                named.append({"video_s": row["video_s"], "x": row["x"], "y": row["y"],
                              "team": identity[0], "number": identity[1]})
    return named


def transaction_vetoes(con: duckdb.DuckDBPyConnection, match_id: int, rows: list[dict], identities: list,
                       start_s: float, end_s: float) -> set[tuple[str, int]]:
    """Camera tracks (angle, track id) whose number the transactions contradict (see the module doc). Needs the
    line-up linked to the transactions (rosters.person_id); without it nothing is vetoed."""
    roster_people = con.execute("SELECT team, number, person_id FROM rosters WHERE match_id = ? AND person_id IS NOT NULL",
                                [match_id]).fetchall()
    if not roster_people:
        return set()
    number_of = {person: (team, number) for team, number, person in roster_people}
    person_of = dict(con.execute("SELECT match_trx_id, person_id FROM events WHERE match_id = ?", [match_id]).fetchall())
    ball_at = defaultdict(list)          # moment -> [((team, number) coded with the ball, ball x, ball y)]
    for row in contests.contests(con, match_id, start_s, end_s):
        coded = number_of.get(person_of.get(row["trx_id"]))
        if row["carrier_found"] and coded is not None:
            ball_at[round(row["video_s"], 1)].append((coded, row["ball_x"], row["ball_y"]))
    near, far = defaultdict(int), defaultdict(int)
    for row, identity in zip(rows, identities):
        if identity is None or row["x"] is None:
            continue
        for coded, ball_x, ball_y in ball_at.get(round(row["video_s"], 1), []):
            if coded != identity:
                continue
            distance = np.hypot(row["x"] - ball_x, row["y"] - ball_y)
            track = (row["angle"], row["track_id"])
            near[track] += distance < VETO_NEAR_M
            far[track] += distance > VETO_FAR_M
    return {track for track in far if far[track] > near[track]}


def player_paths(rows: list[dict], length_m: float, width_m: float) -> dict[tuple[str, str], dict]:
    """{(team, number): {video_s, x, y arrays, conflicts}}: one position a moment (the mean of the player's
    detections then), leaving out moments whose detections disagree by more than CONFLICT_M and positions off
    the oval (beyond shape.MARGIN_M)."""
    by_moment = defaultdict(list)
    for row in rows:
        by_moment[(row["team"], row["number"], round(row["video_s"], 1))].append((row["x"], row["y"]))
    paths = defaultdict(lambda: {"video_s": [], "x": [], "y": [], "conflicts": 0})
    for (team, number, t), points in sorted(by_moment.items(), key=lambda kv: kv[0][2]):
        points = np.array(points)
        path = paths[(team, number)]
        if np.ptp(points[:, 0]) > CONFLICT_M or np.ptp(points[:, 1]) > CONFLICT_M:
            path["conflicts"] += 1
            continue
        x, y = points.mean(axis=0)
        if (x / (length_m / 2 + shape.MARGIN_M)) ** 2 + (y / (width_m / 2 + shape.MARGIN_M)) ** 2 > 1:
            continue
        path["video_s"].append(t)
        path["x"].append(x)
        path["y"].append(y)
    return {key: {**path, **{k: np.array(path[k]) for k in ("video_s", "x", "y")}} for key, path in paths.items()
            if path["video_s"]}


def snap_to_fused(con: duckdb.DuckDBPyConnection, match_id: int, paths: dict, start_s: float, end_s: float) -> dict:
    """The paths with each moment moved onto the nearest fused player of the same team within SNAP_M, and moments
    with none dropped (players without moments left drop out too)."""
    moments = contests.players_by_moment(con, match_id, start_s, end_s)
    snapped = {}
    for (team, number), path in paths.items():
        kept = {"video_s": [], "x": [], "y": []}
        for t, x, y in zip(path["video_s"], path["x"], path["y"]):
            moment = moments.get(round(float(t), 1))
            if moment is None:
                continue
            names, xs, ys = moment
            mine = names == team
            if not mine.any():
                continue
            distances = np.hypot(xs[mine] - x, ys[mine] - y)
            if distances.min() <= SNAP_M:
                kept["video_s"].append(t)
                kept["x"].append(xs[mine][distances.argmin()])
                kept["y"].append(ys[mine][distances.argmin()])
        if kept["video_s"]:
            snapped[(team, number)] = {**{k: np.array(v) for k, v in kept.items()}, "conflicts": path["conflicts"]}
    return snapped


def _running(path: dict, team: str) -> list[dict]:
    """shape.track_steps over the path's continuous stretches."""
    stretch = np.concatenate([[0], np.cumsum(np.diff(path["video_s"]) > MAX_GAP_S)])
    positions = {"track_id": stretch, "video_s": path["video_s"], "x": path["x"], "y": path["y"],
                 "team": np.full(len(stretch), team, dtype=object)}
    return shape.track_steps(positions)


def player_loads(con: duckdb.DuckDBPyConnection, match_id: int, paths: dict, start_s: float, end_s: float) -> list[dict]:
    """One row per named player (see the module doc), by team and then most minutes seen."""
    roster = numbers.load_roster(con, match_id) or {}
    window_minutes = (end_s - start_s) / 60
    result = []
    for (team, number), path in paths.items():
        steps = _running(path, team)
        running_minutes = sum(s["seconds"] for s in steps) / 60
        signs = shape.attack_signs(con, match_id, path["video_s"], np.full(len(path["x"]), team, dtype=object))
        minutes_seen = len(path["video_s"]) / shape.FPS / 60

        def per_minute(metres: float):
            return round(metres / running_minutes, 1) if running_minutes >= MIN_RATE_MINUTES else None

        result.append({
            "team": team, "number": number, "player": roster.get((team, number), ""),
            "minutes_seen": round(minutes_seen, 1), "share_of_window": round(minutes_seen / window_minutes, 2),
            "metres_per_minute": per_minute(sum(s["metres"] for s in steps)),
            "high_speed_per_minute": per_minute(sum(s["metres"] for s in steps if s["speed"] > shape.HIGH_SPEED_MS)),
            "median_up_m": round(float(np.median(path["x"] * signs)), 1),   # + towards the goal the team attacks
            "conflicts": path["conflicts"]})
    return sorted(result, key=lambda r: (r["team"], -r["minutes_seen"]))


def render_heatmap(con: duckdb.DuckDBPyConnection, match_id: int, path: dict, team: str, title: str,
                   length_m: float, width_m: float, out_path: Path) -> Path:
    """A PNG of where the player was: the ground standing up with the team attacking up, warmer where they spent
    longer (see the module doc)."""
    import cv2

    from footylab.objects import replay

    signs = shape.attack_signs(con, match_id, path["video_s"], np.full(len(path["x"]), team, dtype=object))
    to_board, scale = replay.board_transform(length_m, width_m)
    board = replay.draw_ground(length_m, width_m, to_board, scale)
    pixels = to_board(np.column_stack([path["x"] * signs, path["y"] * signs]))
    heat = np.zeros(board.shape[:2], np.float32)
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < heat.shape[1]) & (pixels[:, 1] >= 0) & (pixels[:, 1] < heat.shape[0])
    np.add.at(heat, (pixels[inside, 1], pixels[inside, 0]), 1.0)
    heat = cv2.GaussianBlur(heat, (0, 0), HEAT_SIGMA_M * scale)
    heat /= max(float(heat.max()), 1e-9)
    colours = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = np.clip(heat * 1.6, 0, 0.85)[:, :, None] * (heat > 0.08)[:, :, None]   # the faint edge reads as shadow
    picture = (board * (1 - alpha) + colours * alpha).astype(np.uint8)
    minutes = len(path["video_s"]) / shape.FPS / 60
    picture = replay.draw_text(picture, [(20, 16, title, 26, (240, 240, 240)),
                                         (20, 50, f"{minutes:.1f} min placed  ·  attacking up  ·  warmer = longer there", 18, (200, 205, 200))])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), picture)
    return out_path


def heatmap_name(team: str, number: str, player: str) -> str:
    """A file name for a player's heatmap, e.g. 'melbourne-5-c-petracca.png'."""
    return re.sub(r"[^a-z0-9]+", "-", f"{team} {number} {player}".lower()).strip("-") + ".png"
