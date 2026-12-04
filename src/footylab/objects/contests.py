"""Numbers and pressure at the ball: for every located transaction (a disposal, contest or stoppage with a ball
location), who was around the ball on the tracked ground at that second, joined to what the possession chain did.

Ball: the transaction's coded location (truex/truey: metres from the centre, the venue's frame), turned to our
ground's axes (transaction_axes: the sign pair that puts the transaction's team nearest the coded spot), then
snapped to the nearest fused player of the team in possession within SNAP_M: the likely ball carrier, placed by
tracking. Coded spots sit a median 4.3 m from that player on Melbourne v GWS (round 1 2025), with no time lag
between the transactions and the video (shifts of -3 to +3 s only made it worse), so the coded spot alone is a
few metres out. 81% of located transactions found a carrier; the rest keep the coded spot (carrier_found False).

Per transaction: the nearest opponent's distance from the ball; each team's players within 10 and 20 m (and the
outnumber, team minus opponents, at 10 m); and each team's players goal-side of the ball, between it and the goal
that team defends (attack_directions). Times are whole seconds in the transactions, so positions can be up to
half a second off (a few metres at a sprint), and fusion places about 42 people a moment for 36 players, so
counts run high. Compare teams, zones and quarters rather than reading a count as exact.

Against Champion Data's pressure ratings (the same match, 294 rated transactions with a carrier): opponents within
10 m averaged 3.6 for Physical, 3.2 Closing, 2.5 Corralling, 1.8 None and 0.9 for Set (set shots); the nearest
opponent was a median 3.4-3.5 m for Physical and Closing, 4.8 m for None and 7.0 m for Set. So the measures move
with the ratings, but the gaps are near the error of a single event: use them in aggregate.
"""

from __future__ import annotations

from collections import defaultdict

import duckdb
import numpy as np

SNAP_M = 8.0          # a carrier further than this from the coded spot isn't trusted
NEAR_M, AROUND_M = 10.0, 20.0
MATCH_TOLERANCE_S = 0.5


def located_transactions(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> list[dict]:
    """Located transactions in the window, with their match video time and their chain's outcome."""
    offsets = dict(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    rows = con.execute(
        """SELECT e.period, e.period_secs, e.squad_name, e.fullname, e.statistic_code, e.zone_logical_afl,
                  e.truex, e.truey, e.pressure_level, e.match_trx_id, c.chain_id, c.outcome
           FROM events e LEFT JOIN chains c ON c.match_id = e.match_id AND c.final_trx_id = e.final_trx_id
           WHERE e.match_id = ? AND e.truex IS NOT NULL AND e.squad_name IS NOT NULL
           ORDER BY e.period, e.period_secs, e.match_trx_id""", [match_id]).fetchall()
    keys = ("period", "period_secs", "team", "player", "code", "zone", "coded_x", "coded_y", "pressure", "trx_id",
            "chain_id", "chain_outcome")
    result = []
    for row in rows:
        item = dict(zip(keys, row))
        if item["period"] not in offsets:
            continue
        item["video_s"] = offsets[item["period"]] + item["period_secs"]
        if start_s <= item["video_s"] <= end_s:
            result.append(item)
    return result


def players_by_moment(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> dict:
    """{moment (0.1 s): (team names, x, y)} for confirmed players with a team (their ground track's most common one)."""
    rows = con.execute(
        """WITH placed AS (SELECT video_s, track_id, team, x, y FROM ground_players
                           WHERE match_id = ? AND video_s BETWEEN ? AND ? AND role = 'player' AND track_id IS NOT NULL),
                track_team AS (SELECT track_id, mode(team) AS team FROM placed WHERE team IS NOT NULL GROUP BY track_id)
           SELECT round(p.video_s, 1) AS t, k.team, p.x, p.y FROM placed p JOIN track_team k USING (track_id)
           WHERE k.team <> 'umpire'""", [match_id, start_s - 1, end_s + 1]).fetchnumpy()
    moments = defaultdict(list)
    for i, t in enumerate(rows["t"]):
        moments[float(t)].append(i)
    return {t: (rows["team"][idx], rows["x"][idx], rows["y"][idx]) for t, idx in
            ((t, np.array(i)) for t, i in moments.items())}


def nearest_moment(moments: dict, video_s: float):
    """The tracked moment nearest a transaction's time, within MATCH_TOLERANCE_S, or None."""
    for step in (0.0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3, -0.4, 0.4, -0.5, 0.5):
        t = round(video_s + step, 1)
        if t in moments and abs(step) <= MATCH_TOLERANCE_S:
            return moments[t]
    return None


def transaction_axes(transactions: list[dict], moments: dict) -> tuple[int, int]:
    """(x sign, y sign) turning the transactions' coordinates onto our ground: the pair that puts the transaction's
    own team nearest the coded spot (median over the transactions)."""
    best, best_distance = (1, 1), np.inf
    for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        distances = []
        for item in transactions:
            moment = nearest_moment(moments, item["video_s"])
            if moment is None:
                continue
            teams, xs, ys = moment
            mine = teams == item["team"]
            if mine.any():
                distances.append(np.min(np.hypot(xs[mine] - signs[0] * item["coded_x"], ys[mine] - signs[1] * item["coded_y"])))
        if distances and np.median(distances) < best_distance:
            best, best_distance = signs, float(np.median(distances))
    return best


def contests(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> list[dict]:
    """One dict per located transaction in the window that has tracked players at its moment (see the module doc)."""
    transactions = located_transactions(con, match_id, start_s, end_s)
    moments = players_by_moment(con, match_id, start_s, end_s)
    if not transactions or not moments:
        return []
    sx, sy = transaction_axes(transactions, moments)
    attack = {(period, team): sign for _, period, team, sign in
              con.execute("SELECT * FROM attack_directions WHERE match_id = ?", [match_id]).fetchall()}
    rows = []
    for item in transactions:
        moment = nearest_moment(moments, item["video_s"])
        if moment is None:
            continue
        teams, xs, ys = moment
        mine, theirs = teams == item["team"], (teams != item["team"])
        if not mine.any() or not theirs.any():
            continue
        coded = np.array([sx * item["coded_x"], sy * item["coded_y"]])
        to_mine = np.hypot(xs[mine] - coded[0], ys[mine] - coded[1])
        carrier_found = bool(to_mine.min() <= SNAP_M)
        ball = np.array([xs[mine][to_mine.argmin()], ys[mine][to_mine.argmin()]]) if carrier_found else coded
        d_mine = np.hypot(xs[mine] - ball[0], ys[mine] - ball[1])
        d_theirs = np.hypot(xs[theirs] - ball[0], ys[theirs] - ball[1])
        opponent = next((team for team in set(teams[theirs])), None)
        sign_mine = attack.get((item["period"], item["team"]), 1)
        # goal-side: between the ball and the goal the team defends (behind it, along the team's attacking direction)
        behind_mine = int(np.sum((xs[mine] - ball[0]) * sign_mine < 0))
        behind_theirs = int(np.sum((xs[theirs] - ball[0]) * -sign_mine < 0))
        team_near, opp_near = int(np.sum(d_mine <= NEAR_M)), int(np.sum(d_theirs <= NEAR_M))
        rows.append({
            "period": item["period"], "clock_s": item["period_secs"], "video_s": round(item["video_s"], 2),
            "team": item["team"], "opponent": opponent, "player": item["player"], "code": item["code"],
            "zone": item["zone"], "trx_id": item["trx_id"], "chain_id": item["chain_id"], "chain_outcome": item["chain_outcome"],
            "cd_pressure": item["pressure"], "carrier_found": carrier_found,
            "ball_x": round(float(ball[0]), 2), "ball_y": round(float(ball[1]), 2),
            "carrier_offset_m": round(float(to_mine.min()), 1),
            "nearest_opponent_m": round(float(d_theirs.min()), 1),
            "team_within_10m": team_near, "opponents_within_10m": opp_near, "outnumber_10m": team_near - opp_near,
            "team_within_20m": int(np.sum(d_mine <= AROUND_M)), "opponents_within_20m": int(np.sum(d_theirs <= AROUND_M)),
            "team_goal_side": behind_mine, "opponents_goal_side": behind_theirs,
        })
    return rows


SCORING = {"goal", "behind", "rushed"}


def summarise(rows: list[dict], by: tuple[str, ...]) -> list[dict]:
    """Averages per group (e.g. by team and zone): transactions, how many found their carrier, the nearest opponent's
    median distance, the mean outnumber at 10 m, both teams' mean players goal-side of the ball, and the share of
    transactions whose chain ended in a score."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in by)].append(row)
    summary = []
    for key, items in sorted(groups.items(), key=lambda kv: tuple(str(v) for v in kv[0])):
        summary.append({
            **dict(zip(by, key)), "transactions": len(items),
            "carrier_found": round(float(np.mean([r["carrier_found"] for r in items])), 2),
            "nearest_opponent_m": round(float(np.median([r["nearest_opponent_m"] for r in items])), 1),
            "outnumber_10m": round(float(np.mean([r["outnumber_10m"] for r in items])), 2),
            "team_goal_side": round(float(np.mean([r["team_goal_side"] for r in items])), 1),
            "opponents_goal_side": round(float(np.mean([r["opponents_goal_side"] for r in items])), 1),
            "chain_scored": round(float(np.mean([r["chain_outcome"] in SCORING for r in items])), 2),
        })
    return summary
