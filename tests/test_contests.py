"""Numbers and pressure at the ball, on synthetic matches where the answers are known."""

from __future__ import annotations

import duckdb
import pytest

from footylab.objects.contests import contests, summarise

MATCH = 1


def synthetic(players: list[tuple], events: list[dict], attack=(("Melbourne", 1), ("GWS GIANTS", -1)),
              chains=(), seconds=(10.0,)):
    """ground_players at the given seconds (players: (track_id, team, x, y)), located events, quarter 1 at offset 0."""
    con = duckdb.connect()
    con.execute("CREATE TABLE ground_players (match_id BIGINT, video_s DOUBLE, track_id INTEGER, role VARCHAR, team VARCHAR, "
                "x DOUBLE, y DOUBLE)")
    con.execute("CREATE TABLE sync_offsets (match_id BIGINT, period INTEGER, offset_s DOUBLE)")
    con.execute("CREATE TABLE attack_directions (match_id BIGINT, period BIGINT, team VARCHAR, attack_sign INTEGER)")
    con.execute("CREATE TABLE chains (match_id BIGINT, chain_id BIGINT, final_trx_id BIGINT, outcome VARCHAR)")
    con.execute("CREATE TABLE events (match_id BIGINT, period INTEGER, period_secs DOUBLE, squad_name VARCHAR, fullname VARCHAR, "
                "statistic_code VARCHAR, zone_logical_afl VARCHAR, truex DOUBLE, truey DOUBLE, pressure_level VARCHAR, "
                "match_trx_id BIGINT, final_trx_id BIGINT)")
    con.execute("INSERT INTO sync_offsets VALUES (?, 1, 0.0)", [MATCH])
    con.executemany("INSERT INTO attack_directions VALUES (?, 1, ?, ?)", [[MATCH, t, s] for t, s in attack])
    if chains:
        con.executemany("INSERT INTO chains VALUES (?, ?, ?, ?)", [[MATCH, *c] for c in chains])
    con.executemany("INSERT INTO ground_players VALUES (?, ?, ?, 'player', ?, ?, ?)",
                    [[MATCH, t, track, team, x, y] for t in seconds for track, team, x, y in players])
    con.executemany("INSERT INTO events VALUES (?, 1, ?, ?, 'A Player', ?, ?, ?, ?, ?, ?, ?)",
                    [[MATCH, e["secs"], e["team"], e.get("code", "KKEF"), e.get("zone", "DM"), e["x"], e["y"],
                      e.get("pressure"), e.get("trx", 1), e.get("final", 1)] for e in events])
    return con


# Melbourne carrier at (0, 0); two Melbourne teammates and three GWS players around; two more far away.
PACK = [(1, "Melbourne", 0.0, 0.0), (2, "Melbourne", 6.0, 0.0), (3, "Melbourne", -15.0, 0.0),
        (11, "GWS GIANTS", 4.0, 0.0), (12, "GWS GIANTS", -5.0, 3.0), (13, "GWS GIANTS", 0.0, 8.0),
        (14, "GWS GIANTS", 40.0, 0.0), (4, "Melbourne", -50.0, 10.0)]


def test_the_ball_snaps_to_the_carrier_and_pressure_is_measured_from_them():
    con = synthetic(PACK, [{"secs": 10.0, "team": "Melbourne", "x": 3.0, "y": 0.0}])   # coded 3 m from the carrier

    (row,) = contests(con, MATCH, 0, 20)

    assert row["carrier_found"] and row["carrier_offset_m"] == pytest.approx(3.0)
    assert row["nearest_opponent_m"] == pytest.approx(4.0)               # GWS 11 at (4, 0) from the carrier at (0, 0)
    assert (row["team_within_10m"], row["opponents_within_10m"], row["outnumber_10m"]) == (2, 3, -1)
    assert (row["team_within_20m"], row["opponents_within_20m"]) == (3, 3)


def test_goal_side_counts_follow_each_teams_attacking_direction():
    # Melbourne attack +x: Melbourne players with x < 0 are goal-side; GWS (attacking -x) goal-side means x > 0
    con = synthetic(PACK, [{"secs": 10.0, "team": "Melbourne", "x": 0.0, "y": 0.0}])

    (row,) = contests(con, MATCH, 0, 20)

    assert row["team_goal_side"] == 2          # players at x = -15 and -50
    assert row["opponents_goal_side"] == 2     # GWS at x = 4 and 40


def test_coded_locations_in_a_mirrored_frame_are_turned_onto_the_ground():
    # The transactions' x runs the other way: the carrier at ground (20, 0) is coded at x = -20 (and again at -21)
    players = [(1, "Melbourne", 20.0, 0.0), (11, "GWS GIANTS", 24.0, 0.0), (2, "Melbourne", -20.0, 30.0)]
    con = synthetic(players, [{"secs": 10.0, "team": "Melbourne", "x": -20.0, "y": 0.0, "trx": 1},
                              {"secs": 10.0, "team": "Melbourne", "x": -21.0, "y": 0.0, "trx": 2}])

    rows = contests(con, MATCH, 0, 20)

    assert all(r["carrier_found"] and r["nearest_opponent_m"] == pytest.approx(4.0) for r in rows)


def test_without_a_teammate_near_the_coded_spot_the_coded_spot_is_kept():
    con = synthetic(PACK, [{"secs": 10.0, "team": "Melbourne", "x": 30.0, "y": -30.0}])

    (row,) = contests(con, MATCH, 0, 20)

    assert not row["carrier_found"]
    assert row["nearest_opponent_m"] > 20


def test_a_transaction_with_no_tracked_moment_near_it_is_left_out():
    con = synthetic(PACK, [{"secs": 15.0, "team": "Melbourne", "x": 0.0, "y": 0.0}])   # players tracked only at 10 s

    assert contests(con, MATCH, 0, 20) == []


def test_the_summary_groups_and_counts_chains_that_scored():
    events = [{"secs": 10.0, "team": "Melbourne", "x": 0.0, "y": 0.0, "zone": "F50", "trx": 1, "final": 5},
              {"secs": 10.0, "team": "Melbourne", "x": 0.0, "y": 0.0, "zone": "F50", "trx": 2, "final": 6}]
    con = synthetic(PACK, events, chains=[(100, 5, "goal"), (101, 6, "turnover")])

    (group,) = summarise(contests(con, MATCH, 0, 20), ("team", "zone"))

    assert group["team"] == "Melbourne" and group["zone"] == "F50" and group["transactions"] == 2
    assert group["chain_scored"] == pytest.approx(0.5)
