"""Team shape and running from the fused players on the ground (ground_players): how far up the ground each team
sits, how long and wide it is, and how far its players run, split by which team has the ball.

Positions: confirmed players within MARGIN_M of the oval (99.9% of them; the rest are bad projections), each
counted for their ground track's team (the most common label over the track). "Up the ground" is along the team's attacking direction for that quarter (attack_directions), in
metres from the centre: + towards the goal it attacks.

Shape, per team per moment with at least MIN_PLAYERS of its players placed, then the median over the moments:
centroid (mean position up the ground), length (the spread up the ground between its 10th and 90th percentile
players) and width (the same across the ground). Percentiles rather than extremes, so an extra or misplaced
person doesn't stretch the team (fusion places about 42 people a moment for 36 players).

Running: each ground track's path is smoothed (a centred SMOOTH_S moving average), sampled every STEP_S, and its
steps summed, leaving out steps across gaps in the track and steps faster than MAX_SPEED_MS (a jump between
placements). Per player per minute = the team's distance / its players a moment / minutes. High-speed running is
the distance in steps faster than HIGH_SPEED_MS. There's no GPS to check against, and the smoothing matters: on
Melbourne v GWS (round 1 2025, whole match), 1 s gives 128 m/min (24 m/min above 5.5 m/s), 2 s gives 112 (15),
0.5 s gives 158 (48). Published AFL figures are about 120-130 and 20-30, so treat absolute distances as estimates
(about +-15%). Comparisons between the teams, quarters and possession are on a common footing.

Possession: the team whose possession chain covers the moment (chains, through the sync offsets). Moments between
chains (stoppages, the ball out of play) count as "neither".
"""

from __future__ import annotations

from collections import defaultdict

import duckdb
import numpy as np

MARGIN_M = 10.0
MIN_PLAYERS = 10
SMOOTH_S, STEP_S = 1.0, 1.0
MAX_SPEED_MS = 10.0
HIGH_SPEED_MS = 5.5      # about 20 km/h
FPS = 10.0               # ground_players' rate (objects track's default)


def load_positions(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
                   length_m: float, width_m: float) -> dict[str, np.ndarray]:
    """Confirmed players on (or within MARGIN_M of) the oval in the window, as column arrays, each with their ground
    track's team: the most common team over the track (a moment's own label follows whichever detections are
    merged then, and changes inside most tracks)."""
    return con.execute(
        f"""WITH placed AS (
                SELECT video_s, track_id, team, x, y FROM ground_players
                WHERE match_id = ? AND video_s BETWEEN ? AND ? AND role = 'player' AND track_id IS NOT NULL
                  AND (x / ({length_m} / 2 + {MARGIN_M})) ^ 2 + (y / ({width_m} / 2 + {MARGIN_M})) ^ 2 <= 1),
            track_team AS (
                SELECT track_id, mode(team) AS team FROM placed WHERE team IS NOT NULL GROUP BY track_id)
            SELECT p.video_s, p.track_id, t.team, p.x, p.y FROM placed p JOIN track_team t USING (track_id)
            WHERE t.team <> 'umpire'
            ORDER BY p.track_id, p.video_s""", [match_id, start_s, end_s]).fetchnumpy()


def possession_at(con: duckdb.DuckDBPyConnection, match_id: int, times: np.ndarray) -> np.ndarray:
    """The team in possession at each match video time ('' between chains)."""
    offsets = dict(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    chains = con.execute("SELECT period, start_secs, end_secs, team FROM chains WHERE match_id = ? ORDER BY period, start_secs",
                         [match_id]).fetchall()
    starts = np.array([offsets[p] + s for p, s, _, _ in chains if p in offsets])
    ends = np.array([offsets[p] + e for p, _, e, _ in chains if p in offsets])
    teams = np.array([team for p, _, _, team in chains if p in offsets], dtype=object)
    result = np.full(len(times), "", dtype=object)
    if not len(starts):
        return result
    index = np.searchsorted(starts, times, side="right") - 1
    inside = (index >= 0) & (times <= ends[np.clip(index, 0, None)])
    result[inside] = teams[index[inside]]
    return result


def attack_signs(con: duckdb.DuckDBPyConnection, match_id: int, times: np.ndarray, teams: np.ndarray) -> np.ndarray:
    """+1 or -1 per row: the sign that makes x point towards the goal that row's team attacks in that quarter."""
    offsets = sorted(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall(),
                     key=lambda row: row[1])
    sign_of = {(period, team): sign for _, period, team, sign in
               con.execute("SELECT * FROM attack_directions WHERE match_id = ?", [match_id]).fetchall()}
    starts = np.array([offset for _, offset in offsets])
    periods = np.array([period for period, _ in offsets])[np.clip(np.searchsorted(starts, times, side="right") - 1, 0, None)]
    return np.array([sign_of.get((period, team), 1) for period, team in zip(periods, teams)])


def shape_by_moment(positions: dict, signs: np.ndarray) -> list[dict]:
    """Per (moment, team): players placed, and with MIN_PLAYERS or more of them, centroid, length and width (else
    None: the running normalisation counts every moment, the shape only well-populated ones)."""
    groups = defaultdict(list)
    for i, (t, team) in enumerate(zip(np.round(positions["video_s"], 1), positions["team"])):
        groups[(t, team)].append(i)
    shapes = []
    for (t, team), rows in groups.items():
        if len(rows) < MIN_PLAYERS:
            shapes.append({"video_s": float(t), "team": team, "players": len(rows), "centroid": None, "length": None,
                           "width": None})
            continue
        up = positions["x"][rows] * signs[rows]
        across = positions["y"][rows]
        shapes.append({"video_s": float(t), "team": team, "players": len(rows), "centroid": float(up.mean()),
                       "length": float(np.percentile(up, 90) - np.percentile(up, 10)),
                       "width": float(np.percentile(across, 90) - np.percentile(across, 10))})
    return shapes


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that averages only real samples at the ends (no zero padding)."""
    kernel = np.ones(window)
    return np.convolve(values, kernel, mode="same") / np.convolve(np.ones(len(values)), kernel, mode="same")


def track_steps(positions: dict) -> list[dict]:
    """Smoothed path steps of every ground track (see the module doc): time (the step's end), team, metres, m/s."""
    window, every = max(1, round(SMOOTH_S * FPS)), max(1, round(STEP_S * FPS))
    steps = []
    track_ids = positions["track_id"]
    boundaries = np.flatnonzero(np.diff(track_ids)) + 1
    for rows in np.split(np.arange(len(track_ids)), boundaries):
        if len(rows) < 2 * every:
            continue
        x = _moving_average(positions["x"][rows], window)[::every]
        y = _moving_average(positions["y"][rows], window)[::every]
        t = positions["video_s"][rows][::every]
        metres, seconds = np.hypot(np.diff(x), np.diff(y)), np.diff(t)
        team = positions["team"][rows[0]]
        for end_t, m, s in zip(t[1:], metres, seconds):
            if s <= 0 or s > 2 * STEP_S + 0.05 or m / s > MAX_SPEED_MS:
                continue
            steps.append({"video_s": float(end_t), "team": team, "metres": float(m), "speed": float(m / s)})
    return steps


def summarise(shapes: list[dict], steps: list[dict], possession_of_shape: list[str], possession_of_step: list[str]) -> dict:
    """Per team, overall and by possession (with / without the ball / neither): median shape, running per player-minute."""
    summary = {}
    for team in sorted({s["team"] for s in shapes}):
        result = {}
        for phase, keep in (("all", lambda p: True), ("with the ball", lambda p, team=team: p == team),
                            ("without the ball", lambda p, team=team: p not in ("", team)), ("neither", lambda p: p == "")):
            moments = [s for s, p in zip(shapes, possession_of_shape) if s["team"] == team and keep(p)]
            shaped = [s for s in moments if s["centroid"] is not None]
            runs = [s for s, p in zip(steps, possession_of_step) if s["team"] == team and keep(p)]
            if not moments:
                continue
            players = float(np.mean([s["players"] for s in moments]))
            minutes = len(moments) / FPS / 60

            def median_of(key: str):
                return round(float(np.median([s[key] for s in shaped])), 1) if shaped else None

            result[phase] = {
                "minutes": round(minutes, 1), "players": round(players, 1),
                "centroid_m": median_of("centroid"), "length_m": median_of("length"), "width_m": median_of("width"),
                "metres_per_player_minute": round(sum(r["metres"] for r in runs) / players / minutes, 1) if minutes else None,
                "high_speed_per_player_minute": round(sum(r["metres"] for r in runs if r["speed"] > HIGH_SPEED_MS)
                                                      / players / minutes, 1) if minutes else None,
            }
        summary[team] = result
    return summary


def team_shape(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
               length_m: float, width_m: float) -> dict:
    """Shape and running per team in the window (see the module doc)."""
    positions = load_positions(con, match_id, start_s, end_s, length_m, width_m)
    if not len(positions["video_s"]):
        return {}
    signs = attack_signs(con, match_id, positions["video_s"], positions["team"])
    shapes = shape_by_moment(positions, signs)
    steps = track_steps(positions)
    shape_possession = possession_at(con, match_id, np.array([s["video_s"] for s in shapes]))
    step_possession = possession_at(con, match_id, np.array([s["video_s"] for s in steps]))
    return summarise(shapes, steps, list(shape_possession), list(step_possession))
