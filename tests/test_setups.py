"""Set-ups at stoppages and inside-50 entries, on synthetic matches where the answers are known."""

from __future__ import annotations

import duckdb

from footylab.objects.setups import setups, summarise

MATCH, LENGTH, WIDTH = 1, 160.0, 141.0
TEAMS = ["Melbourne", "GWS GIANTS"]


def synthetic(players: list[tuple], events: list[tuple], chains=(), seconds=(10.0, 13.0)):
    """players: (track_id, team, x, y) at each of `seconds`; events: (secs, trx, code, team, x, y, final_trx)."""
    con = duckdb.connect()
    con.execute("CREATE TABLE ground_players (match_id BIGINT, video_s DOUBLE, track_id INTEGER, role VARCHAR, team VARCHAR, "
                "x DOUBLE, y DOUBLE)")
    con.execute("CREATE TABLE sync_offsets (match_id BIGINT, period INTEGER, offset_s DOUBLE)")
    con.execute("CREATE TABLE attack_directions (match_id BIGINT, period BIGINT, team VARCHAR, attack_sign INTEGER)")
    con.execute("CREATE TABLE chains (match_id BIGINT, chain_id BIGINT, period INTEGER, start_secs DOUBLE, team VARCHAR, "
                "outcome VARCHAR, final_trx_id BIGINT)")
    con.execute("CREATE TABLE events (match_id BIGINT, period INTEGER, period_secs DOUBLE, squad_name VARCHAR, fullname VARCHAR, "
                "statistic_code VARCHAR, zone_logical_afl VARCHAR, truex DOUBLE, truey DOUBLE, pressure_level VARCHAR, "
                "match_trx_id BIGINT, final_trx_id BIGINT)")
    con.execute("INSERT INTO sync_offsets VALUES (1, 1, 0.0)")
    con.executemany("INSERT INTO attack_directions VALUES (1, 1, ?, ?)", [["Melbourne", 1], ["GWS GIANTS", -1]])
    if chains:
        con.executemany("INSERT INTO chains VALUES (1, ?, 1, ?, ?, ?, ?)", [list(c) for c in chains])
    con.executemany("INSERT INTO ground_players VALUES (1, ?, ?, 'player', ?, ?, ?)",
                    [[t, track, team, x, y] for t in seconds for track, team, x, y in players])
    con.executemany("INSERT INTO events VALUES (1, 1, ?, ?, 'A Player', ?, 'DM', ?, ?, NULL, ?, ?)",
                    [[secs, team, code, x, y, trx, final] for secs, trx, code, team, x, y, final in events])
    return con


def test_an_entry_counts_attackers_and_defenders_inside_the_arc_it_goes_into():
    # Melbourne attack +x: the goal is at x = +80, so the arc is within 50 m of (80, 0)
    players = [(1, "Melbourne", 60.0, 0.0), (2, "Melbourne", 45.0, 10.0), (3, "Melbourne", 0.0, 0.0),
               (11, "GWS GIANTS", 70.0, 5.0), (12, "GWS GIANTS", 62.0, -8.0), (13, "GWS GIANTS", 50.0, 20.0),
               (14, "GWS GIANTS", -60.0, 0.0)]
    con = synthetic(players, [(10.0, 5, "IN50", "Melbourne", None, None, 9)], chains=[(100, 8.0, "Melbourne", "goal", 9)])

    (entry,) = setups(con, MATCH, 0, 20, LENGTH, WIDTH)

    assert (entry["attackers_in_arc"], entry["defenders_in_arc"], entry["outnumber_in_arc"]) == (2, 3, -1)
    assert entry["chain_outcome"] == "goal" and entry["scored"]


def test_a_centre_bounce_counts_zones_once_and_credits_first_possession_and_clearance():
    players = [(1, "Melbourne", 0.0, 0.0), (2, "Melbourne", 10.0, 10.0), (3, "Melbourne", 70.0, 0.0),
               (11, "GWS GIANTS", 2.0, 2.0), (12, "GWS GIANTS", -70.0, 0.0)]
    events = [(10.0, 1, "CEBO", "Melbourne", 0.0, 0.0, 9), (10.0, 1, "CEBO", "GWS GIANTS", 0.0, 0.0, 9),   # listed per team
              (12.0, 2, "CBFP", "GWS GIANTS", None, None, 9), (13.0, 3, "CBCL", "GWS GIANTS", None, None, 9)]
    con = synthetic(players, events, chains=[(100, 12.0, "GWS GIANTS", "behind", 9)])

    (bounce,) = setups(con, MATCH, 0, 20, LENGTH, WIDTH)

    assert bounce["kind"] == "centre bounce" and bounce["spot_known"]
    assert bounce["Melbourne centre_square"] == 2 and bounce["GWS GIANTS centre_square"] == 1
    assert bounce["Melbourne within 10m"] == 1 and bounce["GWS GIANTS within 10m"] == 1
    assert (bounce["first_possession"], bounce["clearance"]) == ("GWS GIANTS", "GWS GIANTS")
    (melbourne, gws) = summarise([bounce], TEAMS)
    assert gws["first_possession_won"] == 1.0 and gws["next_chain_scored_for"] == 1.0
    assert melbourne["clearance_won"] == 0.0


def test_a_ball_up_takes_its_spot_from_the_next_located_transaction():
    players = [(1, "Melbourne", 30.0, 20.0), (2, "Melbourne", 34.0, 20.0), (11, "GWS GIANTS", 31.0, 22.0),
               (12, "GWS GIANTS", -40.0, 0.0)]
    events = [(10.0, 1, "BUTU", "Melbourne", None, None, 9), (13.0, 2, "HBEF", "Melbourne", 30.0, 20.0, 9)]
    con = synthetic(players, events)

    (ball_up,) = [r for r in setups(con, MATCH, 0, 20, LENGTH, WIDTH) if r["kind"] == "ball-up"]

    assert ball_up["spot_known"]
    assert ball_up["Melbourne within 10m"] == 2 and ball_up["GWS GIANTS within 10m"] == 1
