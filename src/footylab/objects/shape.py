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
    """Smoothed path steps of every ground track (see the module doc): time (the step's end), team, metres, seconds, m/s."""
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
            steps.append({"video_s": float(end_t), "team": team, "metres": float(m), "seconds": float(s), "speed": float(m / s)})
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


# Context: shape by where the ball is, and what happens after a turnover. Both are measured at transactions (the
# only moments the ball's place is known), so they rest on objects.contests' ball spots.

ZONE_FOR_OPPONENT = {"D50": "F50", "DM": "AM", "AM": "DM", "F50": "D50", "CB": "CB"}   # the same spot, the other way
ZONE_ORDER = ("D50", "DM", "CB", "AM", "F50")
TURNOVER_AFTER_S = (5.0, 10.0)


def shape_by_ball_zone(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
                       length_m: float, width_m: float) -> list[dict]:
    """Each team's median centroid, length and width at located transactions, by where the ball was from that
    team's own end (D50 = in its defensive 50 ... F50 = in its forward 50) and whether it had the ball."""
    from footylab.objects import contests

    rows = contests.contests(con, match_id, start_s, end_s)
    positions = load_positions(con, match_id, start_s - 1, end_s + 1, length_m, width_m)
    if not rows or not len(positions["video_s"]):
        return []
    signs = attack_signs(con, match_id, positions["video_s"], positions["team"])
    by_moment = defaultdict(dict)
    for shape in shape_by_moment(positions, signs):
        if shape["centroid"] is not None:
            by_moment[round(shape["video_s"], 1)][shape["team"]] = shape
    groups = defaultdict(list)
    for row in rows:
        if row["zone"] not in ZONE_FOR_OPPONENT:
            continue
        shapes = by_moment.get(round(row["video_s"], 1), {})
        for team, shape in shapes.items():
            mine = team == row["team"]
            zone = row["zone"] if mine else ZONE_FOR_OPPONENT[row["zone"]]
            groups[(team, "with the ball" if mine else "without the ball", zone)].append(shape)
    result = []
    for (team, phase, zone), shapes in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], ZONE_ORDER.index(kv[0][2]))):
        result.append({"team": team, "phase": phase, "ball_in": zone, "transactions": len(shapes),
                       "centroid_m": round(float(np.median([s["centroid"] for s in shapes])), 1),
                       "length_m": round(float(np.median([s["length"] for s in shapes])), 1),
                       "width_m": round(float(np.median([s["width"] for s in shapes])), 1)})
    return result


def after_turnovers(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float,
                    length_m: float, width_m: float) -> list[dict]:
    """For chains that ended in a turnover: how far each team's centroid moved (along its own attacking direction) in
    the TURNOVER_AFTER_S seconds after, the team that lost the ball and the team that won it, and how many of the
    losing team's players were goal-side of the ball when it was lost (the chain's last located transaction)."""
    from footylab.objects import contests

    offsets = dict(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    chains = con.execute("""SELECT period, end_secs, team, opponent, chain_id FROM chains
                            WHERE match_id = ? AND outcome = 'turnover'""", [match_id]).fetchall()
    positions = load_positions(con, match_id, start_s, end_s + max(TURNOVER_AFTER_S) + 1, length_m, width_m)
    if not len(positions["video_s"]):
        return []
    signs = attack_signs(con, match_id, positions["video_s"], positions["team"])
    centroid = {(round(s["video_s"], 1), s["team"]): s["centroid"] for s in shape_by_moment(positions, signs)
                if s["centroid"] is not None}
    last_spot = {}       # chain id -> its last located transaction (rows come in time order, so the last one wins)
    for row in contests.contests(con, match_id, start_s, end_s):
        last_spot[row["chain_id"]] = row
    moments = contests.players_by_moment(con, match_id, start_s, end_s)
    attack = {(p, t): s for _, p, t, s in con.execute("SELECT * FROM attack_directions WHERE match_id = ?",
                                                      [match_id]).fetchall()}
    events = []
    for period, end_secs, lost, won, chain_id in chains:
        if period not in offsets:
            continue
        t0 = offsets[period] + end_secs
        if not start_s <= t0 <= end_s:
            continue
        item = {"period": period, "clock_s": end_secs, "lost": lost, "won": won}
        for team, role in ((lost, "lost"), (won, "won")):
            start = centroid.get((round(t0, 1), team))
            for after in TURNOVER_AFTER_S:
                later = centroid.get((round(t0 + after, 1), team))
                item[f"{role}_moved_{after:.0f}s"] = None if start is None or later is None else round(later - start, 1)
        spot = last_spot.get(chain_id)
        moment = contests.nearest_moment(moments, t0)
        if spot is not None and moment is not None:
            names, xs, ys = moment
            sign = attack.get((period, lost), 1)
            item["lost_goal_side"] = int(np.sum((names == lost) & ((xs - spot["ball_x"]) * sign < 0)))
        else:
            item["lost_goal_side"] = None
        events.append(item)
    summary = []
    for team in sorted({e["lost"] for e in events} | {e["won"] for e in events}):
        lost = [e for e in events if e["lost"] == team]
        won = [e for e in events if e["won"] == team]

        def mean(items, key):
            values = [e[key] for e in items if e[key] is not None]
            return round(float(np.mean(values)), 1) if values else None
        summary.append({"team": team, "turnovers_lost": len(lost), "turnovers_won": len(won),
                        "goal_side_when_lost": mean(lost, "lost_goal_side"),
                        "moved_5s_after_losing_m": mean(lost, "lost_moved_5s"),
                        "moved_10s_after_losing_m": mean(lost, "lost_moved_10s"),
                        "moved_5s_after_winning_m": mean(won, "won_moved_5s"),
                        "moved_10s_after_winning_m": mean(won, "won_moved_10s")})
    return summary
