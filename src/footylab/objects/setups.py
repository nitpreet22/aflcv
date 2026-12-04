"""Set-ups: how each team stood at every stoppage and inside-50 entry, and what came of it.

Stoppages begin with a throw-up in the transactions: a centre bounce (CEBO, or CETU when it was thrown up instead;
the two together give one per bounce), ball-up (BUTU) or throw-in (THIN). At
the throw-up's second: each team's players within 10 and 20 m of the stoppage spot and goal-side of it, and for
centre bounces each team's players per starting zone (objects.formation: the arcs, the centre square, the wings).
The spot is the centre for a bounce; for a ball-up or throw-in, whose rows carry no location, it is the first
located transaction within SPOT_WITHIN_S after the throw-up (usually the first disposal out of the contest), placed
on its carrier as objects.contests does, else unknown. What came of it: the teams credited with first possession
and the clearance (CBFP/BUFP/TIFP and CBCL/BUCL/TICL within OUTCOME_WITHIN_S), and the outcome of the next chain.

Inside-50 entries (IN50, which carry no location either): at the entry's second, the attacking team's players and
the defenders inside the 50 m arc the attack goes into, the outnumber there, and whether the chain scored.

Positions are fusion's: about 42 people a moment for 36 players, and transaction times are whole seconds. So
counts run high and are best compared between teams, kinds and outcomes.
"""

from __future__ import annotations

from collections import defaultdict

import duckdb
import numpy as np

from footylab.objects import contests
from footylab.objects.formation import zone_of

THROW_UPS = {"CEBO": "centre bounce", "CETU": "centre bounce", "BUTU": "ball-up", "THIN": "throw-in"}   # CETU: a re-thrown bounce
FIRST_POSSESSION = {"CBFP", "BUFP", "TIFP"}
CLEARANCE = {"CBCL", "BUCL", "TICL"}
ENTRY = "IN50"
SPOT_WITHIN_S, OUTCOME_WITHIN_S = 6.0, 10.0
ARC_M = 50.0
SCORING = {"goal", "behind", "rushed"}


def _events(con: duckdb.DuckDBPyConnection, match_id: int, offsets: dict) -> list[dict]:
    rows = con.execute("""SELECT period, period_secs, match_trx_id, statistic_code, squad_name FROM events
                          WHERE match_id = ? ORDER BY period, period_secs, match_trx_id""", [match_id]).fetchall()
    return [{"period": p, "secs": s, "trx": trx, "code": code, "team": team, "video_s": offsets[p] + s}
            for p, s, trx, code, team in rows if p in offsets]


def _next_chain_outcome(con: duckdb.DuckDBPyConnection, match_id: int, period: int, secs: float):
    row = con.execute("""SELECT team, outcome FROM chains WHERE match_id = ? AND period = ? AND start_secs >= ?
                         ORDER BY start_secs LIMIT 1""", [match_id, period, secs - 1]).fetchone()
    return row if row else (None, None)


def setups(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float, length_m: float,
           width_m: float) -> list[dict]:
    """One dict per stoppage and inside-50 entry in the window with tracked players at its moment."""
    offsets = dict(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    teams = [row[0] for row in con.execute("SELECT DISTINCT squad_name FROM events WHERE match_id = ? AND squad_name IS NOT NULL",
                                           [match_id]).fetchall()]
    attack = {(period, team): sign for _, period, team, sign in
              con.execute("SELECT * FROM attack_directions WHERE match_id = ?", [match_id]).fetchall()}
    events = [e for e in _events(con, match_id, offsets) if start_s <= e["video_s"] <= end_s]
    moments = contests.players_by_moment(con, match_id, start_s, end_s)
    located = contests.contests(con, match_id, start_s, end_s)   # ball spots, placed on carriers
    seen = {str(name) for names, _, _ in moments.values() for name in names}
    teams = sorted(set(teams) | seen)            # both squads, even where the transactions name only one
    rows = []
    seen_throw_ups = set()
    for i, event in enumerate(events):
        if event["code"] not in THROW_UPS and event["code"] != ENTRY:
            continue
        moment = contests.nearest_moment(moments, event["video_s"])
        if moment is None:
            continue
        names, xs, ys = moment
        base = {"period": event["period"], "clock_s": event["secs"], "video_s": round(event["video_s"], 2)}
        if event["code"] == ENTRY:
            team = event["team"]
            opponent = next((t for t in teams if t != team), None)
            sign = attack.get((event["period"], team), 1)
            goal = np.array([sign * length_m / 2, 0.0])
            in_arc = np.hypot(xs - goal[0], ys - goal[1]) <= ARC_M
            attackers, defenders = int(np.sum(in_arc & (names == team))), int(np.sum(in_arc & (names == opponent)))
            chain_team, outcome = _chain_of_entry(con, match_id, event)
            rows.append({**base, "kind": "inside 50", "team": team, "opponent": opponent,
                         "attackers_in_arc": attackers, "defenders_in_arc": defenders,
                         "outnumber_in_arc": attackers - defenders, "chain_outcome": outcome,
                         "scored": outcome in SCORING})
            continue
        key = (event["period"], event["secs"], event["code"])
        if key in seen_throw_ups:      # one throw-up can be listed once per team
            continue
        seen_throw_ups.add(key)
        kind = THROW_UPS[event["code"]]
        if kind == "centre bounce":
            spot = np.array([0.0, 0.0])
        else:
            after = [r for r in located if 0 <= r["video_s"] - event["video_s"] <= SPOT_WITHIN_S]
            spot = np.array([after[0]["ball_x"], after[0]["ball_y"]]) if after else None
        follow = [e for e in events[i + 1:] if 0 <= e["video_s"] - event["video_s"] <= OUTCOME_WITHIN_S]
        first_possession = next((e["team"] for e in follow if e["code"] in FIRST_POSSESSION), None)
        clearance = next((e["team"] for e in follow if e["code"] in CLEARANCE), None)
        chain_team, outcome = _next_chain_outcome(con, match_id, event["period"], event["secs"])
        row = {**base, "kind": kind, "spot_known": spot is not None, "first_possession": first_possession,
               "clearance": clearance, "next_chain_team": chain_team, "next_chain_outcome": outcome}
        for team in teams:
            mine = names == team
            sign = attack.get((event["period"], team), 1)
            if spot is not None:
                d = np.hypot(xs[mine] - spot[0], ys[mine] - spot[1])
                row[f"{team} within 10m"] = int(np.sum(d <= 10))
                row[f"{team} within 20m"] = int(np.sum(d <= 20))
                row[f"{team} goal-side"] = int(np.sum((xs[mine] - spot[0]) * sign < 0))
            if kind == "centre bounce":
                zones = defaultdict(int)
                for x, y in zip(xs[mine], ys[mine]):
                    zones[zone_of(x, y, length_m, width_m)] += 1
                for zone in ("centre_square", "L_arc", "R_arc", "near_wing", "far_wing", "between"):
                    row[f"{team} {zone}"] = zones[zone]
        rows.append(row)
    return rows


def _chain_of_entry(con: duckdb.DuckDBPyConnection, match_id: int, event: dict):
    row = con.execute("""SELECT c.team, c.outcome FROM events e JOIN chains c ON c.match_id = e.match_id
                         AND c.final_trx_id = e.final_trx_id WHERE e.match_id = ? AND e.match_trx_id = ? LIMIT 1""",
                      [match_id, event["trx"]]).fetchone()
    return row if row else (None, None)


def summarise(rows: list[dict], teams: list[str]) -> list[dict]:
    """Per kind and team: how many, the share of first possessions and clearances won, numbers at the contest
    (mean players within 10 m, own minus opponent's) and the share of next chains that scored; for inside-50
    entries, mean attackers and defenders in the arc, the share that scored, and that share when the attackers
    were level or better against when outnumbered."""
    summary = []
    for kind in ("centre bounce", "ball-up", "throw-in"):
        items = [r for r in rows if r["kind"] == kind]
        if not items:
            continue
        for team in teams:
            other = next((t for t in teams if t != team), None)
            spotted = [r for r in items if r["spot_known"]]
            summary.append({
                "kind": kind, "team": team, "count": len(items),
                "first_possession_won": round(float(np.mean([r["first_possession"] == team for r in items])), 2),
                "clearance_won": round(float(np.mean([r["clearance"] == team for r in items])), 2),
                "numbers_within_10m": round(float(np.mean([r[f"{team} within 10m"] - r[f"{other} within 10m"]
                                                           for r in spotted])), 2) if spotted else None,
                "next_chain_scored_for": round(float(np.mean([r["next_chain_team"] == team and r["next_chain_outcome"] in SCORING
                                                              for r in items])), 2)})
    entries = [r for r in rows if r["kind"] == "inside 50"]
    for team in teams:
        mine = [r for r in entries if r["team"] == team]
        if not mine:
            continue
        level = [r for r in mine if r["outnumber_in_arc"] >= 0]
        short = [r for r in mine if r["outnumber_in_arc"] < 0]
        summary.append({
            "kind": "inside 50", "team": team, "count": len(mine),
            "attackers_in_arc": round(float(np.mean([r["attackers_in_arc"] for r in mine])), 1),
            "defenders_in_arc": round(float(np.mean([r["defenders_in_arc"] for r in mine])), 1),
            "scored": round(float(np.mean([r["scored"] for r in mine])), 2),
            "scored_when_level_or_up": round(float(np.mean([r["scored"] for r in level])), 2) if level else None,
            "scored_when_outnumbered": round(float(np.mean([r["scored"] for r in short])), 2) if short else None,
            "entries_level_or_up": len(level), "entries_outnumbered": len(short)})
    columns = list(dict.fromkeys(key for row in summary for key in row))   # one table: every row has every column
    return [{key: row.get(key) for key in columns} for row in summary]
