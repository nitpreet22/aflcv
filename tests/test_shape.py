"""Team shape and running from ground_players, on synthetic matches where the answers are known."""

from __future__ import annotations

import duckdb
import numpy as np
import pytest

from footylab.objects.shape import team_shape

MATCH, LENGTH, WIDTH = 1, 160.0, 140.0


def synthetic_match(players: list[dict], chains=(), attack=(("Melbourne", 1), ("GWS GIANTS", -1))):
    """An in-memory database with ground_players for quarter 1 (offset 0 s) at 10 fps.
    players: dicts with track_id, team, and a function path(t) -> (x, y), over seconds 0-20."""
    con = duckdb.connect()
    con.execute("CREATE TABLE ground_players (match_id BIGINT, video_s DOUBLE, track_id INTEGER, role VARCHAR, "
                "team VARCHAR, x DOUBLE, y DOUBLE, vx DOUBLE, vy DOUBLE, cameras INTEGER)")
    con.execute("CREATE TABLE sync_offsets (match_id BIGINT, period INTEGER, offset_s DOUBLE)")
    con.execute("CREATE TABLE attack_directions (match_id BIGINT, period BIGINT, team VARCHAR, attack_sign INTEGER)")
    con.execute("CREATE TABLE chains (match_id BIGINT, period INTEGER, start_secs DOUBLE, end_secs DOUBLE, team VARCHAR)")
    con.execute("INSERT INTO sync_offsets VALUES (?, 1, 0.0)", [MATCH])
    con.executemany("INSERT INTO attack_directions VALUES (?, 1, ?, ?)", [[MATCH, team, sign] for team, sign in attack])
    if chains:
        con.executemany("INSERT INTO chains VALUES (?, 1, ?, ?, ?)", [[MATCH, *chain] for chain in chains])
    rows = []
    for step in range(200):
        t = step / 10
        for p in players:
            x, y = p["path"](t)
            rows.append([MATCH, t, p["track_id"], "player", p.get("label", lambda t: p["team"])(t), x, y, 0.0, 0.0, 2])
    con.executemany("INSERT INTO ground_players VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return con


def standing(track_id, team, x, y):
    return {"track_id": track_id, "team": team, "path": lambda t, x=x, y=y: (x, y)}


def test_a_team_sits_up_the_ground_towards_the_goal_it_attacks():
    # Both teams stand in the same place (x 10..30); Melbourne attacks +x, GWS -x.
    players = [standing(i, "Melbourne", 10 + 2 * i, -10 + i) for i in range(11)]
    players += [standing(100 + i, "GWS GIANTS", 10 + 2 * i, -10 + i) for i in range(11)]

    result = team_shape(synthetic_match(players), MATCH, 0, 20, LENGTH, WIDTH)

    assert result["Melbourne"]["all"]["centroid_m"] == pytest.approx(20.0)
    assert result["GWS GIANTS"]["all"]["centroid_m"] == pytest.approx(-20.0)
    xs, ys = np.array([10 + 2 * i for i in range(11)]), np.array([-10 + i for i in range(11)])
    assert result["Melbourne"]["all"]["length_m"] == pytest.approx(np.percentile(xs, 90) - np.percentile(xs, 10), abs=0.1)
    assert result["Melbourne"]["all"]["width_m"] == pytest.approx(np.percentile(ys, 90) - np.percentile(ys, 10), abs=0.1)


def test_running_counts_metres_per_player_minute_and_high_speed_separately():
    # Ten Melbourne players jog at 4 m/s; one sprints at 7 m/s (above 5.5 m/s), all for 20 s.
    players = [{"track_id": i, "team": "Melbourne", "path": lambda t, i=i: (-60 + 4 * t, -40 + 6 * i)} for i in range(10)]
    players.append({"track_id": 50, "team": "Melbourne", "path": lambda t: (-60 + 7 * t, 30.0)})

    melbourne = team_shape(synthetic_match(players), MATCH, 0, 20, LENGTH, WIDTH)["Melbourne"]["all"]

    # A 20 s track sampled every second has 19 steps, and the smoothing shortens the first and last a little.
    minutes, running_s = 20 / 60, 19
    expected = (10 * 4 + 7) * running_s / 11 / minutes       # metres / players / minutes, about 243 m/min
    assert melbourne["metres_per_player_minute"] == pytest.approx(expected, rel=0.06)
    assert melbourne["high_speed_per_player_minute"] == pytest.approx(7 * running_s / 11 / minutes, rel=0.06)


def test_a_jump_faster_than_any_player_is_not_counted_as_running():
    players = [standing(i, "Melbourne", -30 + 3 * i, 0.0) for i in range(10)]
    # one player stands still but is placed 40 m away for half a second (a misplacement), then back
    players.append({"track_id": 99, "team": "Melbourne", "path": lambda t: (40.0, 0.0) if 10 <= t < 10.5 else (0.0, 0.0)})

    melbourne = team_shape(synthetic_match(players), MATCH, 0, 20, LENGTH, WIDTH)["Melbourne"]["all"]

    assert melbourne["metres_per_player_minute"] < 10   # smoothing leaves at most a few metres, never 80


def test_shape_is_split_by_which_team_has_the_ball():
    # Melbourne push up to x=+30 while they have the ball (0-10 s) and drop back to x=-30 after (10-20 s).
    players = [{"track_id": i, "team": "Melbourne", "path": lambda t, i=i: (30.0 if t < 10 else -30.0, -20 + 4 * i)}
               for i in range(11)]
    players += [standing(100 + i, "GWS GIANTS", 0.0, -20 + 4 * i) for i in range(11)]
    con = synthetic_match(players, chains=[(0.0, 9.9, "Melbourne"), (10.0, 20.0, "GWS GIANTS")])

    melbourne = team_shape(con, MATCH, 0, 20, LENGTH, WIDTH)["Melbourne"]

    assert melbourne["with the ball"]["centroid_m"] == pytest.approx(30.0)
    assert melbourne["without the ball"]["centroid_m"] == pytest.approx(-30.0)


def test_a_track_counts_for_its_most_common_team_even_when_a_moments_label_flips():
    players = [standing(i, "Melbourne", -30 + 3 * i, 0.0) for i in range(10)]
    # track 7's label flips to GWS for 2 s of its 20: it is still a Melbourne player throughout
    players[7] = {**players[7], "label": lambda t: "GWS GIANTS" if 5 <= t < 7 else "Melbourne"}

    result = team_shape(synthetic_match(players), MATCH, 0, 20, LENGTH, WIDTH)

    assert "GWS GIANTS" not in result
    assert result["Melbourne"]["all"]["players"] == pytest.approx(10.0)


def with_transactions(con, events, chains=()):
    """Add the transactions (events) and full chains the context views read. events: (secs, team, zone, x, y, chain_id);
    chains: (chain_id, start_secs, end_secs, team, opponent, outcome). A chain's final_trx_id is its id."""
    con.execute("DROP TABLE chains")
    con.execute("CREATE TABLE chains (match_id BIGINT, chain_id BIGINT, period INTEGER, start_secs DOUBLE, end_secs DOUBLE, "
                "team VARCHAR, opponent VARCHAR, outcome VARCHAR, final_trx_id BIGINT)")
    con.execute("CREATE TABLE events (match_id BIGINT, period INTEGER, period_secs DOUBLE, squad_name VARCHAR, fullname VARCHAR, "
                "statistic_code VARCHAR, zone_logical_afl VARCHAR, truex DOUBLE, truey DOUBLE, pressure_level VARCHAR, "
                "match_trx_id BIGINT, final_trx_id BIGINT)")
    if chains:
        con.executemany("INSERT INTO chains VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)",
                        [[MATCH, chain_id, start, end, team, opponent, outcome, chain_id]
                         for chain_id, start, end, team, opponent, outcome in chains])
    con.executemany("INSERT INTO events VALUES (?, 1, ?, ?, 'A Player', 'KICK', ?, ?, ?, NULL, ?, ?)",
                    [[MATCH, secs, team, zone, x, y, i, chain_id] for i, (secs, team, zone, x, y, chain_id) in enumerate(events)])
    return con


def test_shape_by_ball_zone_counts_the_ball_from_each_teams_own_end():
    from footylab.objects.shape import shape_by_ball_zone

    # Melbourne attack +x and have the ball in their forward 50 (x 60); everyone stands around it.
    players = [standing(i, "Melbourne", 40 + 2 * i, -10 + 2 * i) for i in range(11)]
    players += [standing(100 + i, "GWS GIANTS", 45 + 2 * i, -10 + 2 * i) for i in range(11)]
    con = with_transactions(synthetic_match(players), [(5.0, "Melbourne", "F50", 60.0, 0.0, 1)])

    rows = {(r["team"], r["phase"]): r for r in shape_by_ball_zone(con, MATCH, 0, 20, LENGTH, WIDTH)}

    assert rows[("Melbourne", "with the ball")]["ball_in"] == "F50"
    assert rows[("Melbourne", "with the ball")]["centroid_m"] == pytest.approx(50.0)
    # the same spot is GWS's defensive 50, and up the ground for GWS (attacking -x) is negative
    assert rows[("GWS GIANTS", "without the ball")]["ball_in"] == "D50"
    assert rows[("GWS GIANTS", "without the ball")]["centroid_m"] == pytest.approx(-55.0)


def test_after_a_turnover_each_team_moves_along_its_own_attacking_direction():
    from footylab.objects.shape import after_turnovers

    # Melbourne (attacking +x) lose the ball at 5 s, then retreat at 1 m/s; GWS (attacking -x) push at 2 m/s.
    def path(x, y, speed):
        return lambda t, x=x, y=y: (x + speed * max(0.0, t - 5.0), y)
    players = [{"track_id": i, "team": "Melbourne", "path": path(10 + 2 * i, -20 + 4 * i, -1.0)} for i in range(11)]
    players += [{"track_id": 100 + i, "team": "GWS GIANTS", "path": path(20 + 2 * i, -18 + 4 * i, -2.0)} for i in range(11)]
    con = with_transactions(synthetic_match(players), [(5.0, "Melbourne", "AM", 30.0, 0.0, 1)],
                            chains=[(1, 0.0, 5.0, "Melbourne", "GWS GIANTS", "turnover")])

    result = {r["team"]: r for r in after_turnovers(con, MATCH, 0, 20, LENGTH, WIDTH)}

    melbourne, gws = result["Melbourne"], result["GWS GIANTS"]
    assert (melbourne["turnovers_lost"], gws["turnovers_won"]) == (1, 1)
    assert melbourne["moved_5s_after_losing_m"] == pytest.approx(-5.0)
    assert melbourne["moved_10s_after_losing_m"] == pytest.approx(-10.0)
    assert gws["moved_5s_after_winning_m"] == pytest.approx(10.0)
    assert gws["moved_10s_after_winning_m"] == pytest.approx(20.0)
    # no Melbourne player is within 8 m of the coded spot (30, 0), so the ball stays there; the ten behind it are goal-side
    assert melbourne["goal_side_when_lost"] == 10
