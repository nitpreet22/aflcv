"""Player loads and heatmaps from number-named camera tracks, on synthetic matches where the answers are known."""

from __future__ import annotations

import duckdb
import numpy as np
import pytest

from footylab.objects import players

MATCH, LENGTH, WIDTH = 1, 160.0, 140.0


def synthetic(camera_tracks: list[dict], attack_sign: int = 1, transactions=()):
    """camera_tracks: dicts with angle, track_id, team, number (read at 0, 1, 2 ... s; None: never read) and
    path(t) -> (x, y), over 0-20 s at 10 fps. Each path is also a fused ground track, so every named moment snaps
    to itself. transactions: (secs, team, person_id, x, y) located transactions."""
    con = duckdb.connect()
    con.execute("CREATE TABLE object_tracks (match_id BIGINT, angle VARCHAR, video_s DOUBLE, role VARCHAR, track_id INTEGER, "
                "team VARCHAR, ground_x DOUBLE, ground_y DOUBLE)")
    con.execute("CREATE TABLE ground_players (match_id BIGINT, video_s DOUBLE, track_id INTEGER, role VARCHAR, team VARCHAR, "
                "x DOUBLE, y DOUBLE)")
    con.execute("CREATE TABLE number_reads (match_id BIGINT, angle VARCHAR, video_s DOUBLE, track_id INTEGER, number VARCHAR, "
                "probability DOUBLE, reader VARCHAR)")
    con.execute("CREATE TABLE rosters (match_id BIGINT, team VARCHAR, number VARCHAR, player VARCHAR, person_id BIGINT)")
    con.execute("CREATE TABLE sync_offsets (match_id BIGINT, period INTEGER, offset_s DOUBLE)")
    con.execute("CREATE TABLE attack_directions (match_id BIGINT, period BIGINT, team VARCHAR, attack_sign INTEGER)")
    con.execute("CREATE TABLE events (match_id BIGINT, period INTEGER, period_secs DOUBLE, squad_name VARCHAR, fullname VARCHAR, "
                "statistic_code VARCHAR, zone_logical_afl VARCHAR, truex DOUBLE, truey DOUBLE, pressure_level VARCHAR, "
                "match_trx_id BIGINT, final_trx_id BIGINT, person_id BIGINT)")
    con.execute("CREATE TABLE chains (match_id BIGINT, chain_id BIGINT, period INTEGER, final_trx_id BIGINT, outcome VARCHAR)")
    if transactions:
        con.executemany("INSERT INTO events VALUES (1, 1, ?, ?, 'A Player', 'KICK', 'DM', ?, ?, NULL, ?, 0, ?)",
                        [[secs, team, x, y, i, person] for i, (secs, team, person, x, y) in enumerate(transactions)])
    con.execute("INSERT INTO sync_offsets VALUES (1, 1, 0.0)")
    con.execute("INSERT INTO attack_directions VALUES (1, 1, 'Melbourne', ?)", [attack_sign])
    con.execute("INSERT INTO rosters VALUES (1, 'Melbourne', '5', 'C. Petracca', 1), (1, 'Melbourne', '13', 'C. Oliver', 2)")
    objects, ground, reads = [], [], []
    for track in camera_tracks:
        for step in range(200):
            t = step / 10
            x, y = track["path"](t)
            objects.append([MATCH, track["angle"], t, "player", track["track_id"], track["team"], x, y])
            ground.append([MATCH, t, track["track_id"], "player", track["team"], x, y])
            if step % 10 == 0 and track["number"] is not None:
                reads.append([MATCH, track["angle"], t, track["track_id"], track["number"], 0.97, "test"])
    con.executemany("INSERT INTO object_tracks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", objects)
    con.executemany("INSERT INTO ground_players VALUES (?, ?, ?, ?, ?, ?, ?)", ground)
    con.executemany("INSERT INTO number_reads VALUES (?, ?, ?, ?, ?, ?, ?)", reads)
    return con


def loads(con):
    paths = players.player_paths(players.named_rows(con, MATCH, 0, 20), LENGTH, WIDTH)
    paths = players.snap_to_fused(con, MATCH, paths, 0, 20)
    return {r["player"]: r for r in players.player_loads(con, MATCH, paths, 0, 20)}, paths


def test_a_numbered_runner_gets_named_minutes_running_and_position(monkeypatch):
    monkeypatch.setattr(players, "MIN_RATE_MINUTES", 0.2)        # the synthetic window is only 20 s
    runner = {"angle": "side", "track_id": 1, "team": "Melbourne", "number": "5", "path": lambda t: (-40 + 4 * t, 10.0)}

    result, _ = loads(synthetic([runner]))

    petracca = result["C. Petracca"]
    assert petracca["minutes_seen"] == pytest.approx(20 / 60, abs=0.05)
    assert petracca["metres_per_minute"] == pytest.approx(240.0, rel=0.06)     # 4 m/s
    assert petracca["high_speed_per_minute"] == 0.0                            # under 5.5 m/s
    assert petracca["median_up_m"] == pytest.approx(0.0, abs=1.0)              # x runs -40 to +40


def test_position_is_measured_towards_the_goal_the_team_attacks():
    defender = {"angle": "side", "track_id": 1, "team": "Melbourne", "number": "5", "path": lambda t: (60.0, 0.0)}

    result, _ = loads(synthetic([defender], attack_sign=-1))     # attacking -x: x = +60 is deep in defence

    assert result["C. Petracca"]["median_up_m"] == pytest.approx(-60.0)
    assert result["C. Petracca"]["metres_per_minute"] is None    # 20 s of running is too little for a rate


def test_two_cameras_on_one_player_count_once_and_a_number_in_two_places_is_left_out():
    seen_twice = [{"angle": "side", "track_id": 1, "team": "Melbourne", "number": "5", "path": lambda t: (0.0, 0.0)},
                  {"angle": "behind_left", "track_id": 2, "team": "Melbourne", "number": "5", "path": lambda t: (0.5, 0.0)}]
    # number 13 is read on two tracks 20 m apart for the whole window: neither place can be trusted
    in_two_places = [{"angle": "side", "track_id": 3, "team": "Melbourne", "number": "13", "path": lambda t: (-20.0, 0.0)},
                     {"angle": "side", "track_id": 4, "team": "Melbourne", "number": "13", "path": lambda t: (0.0, 20.0)}]

    result, _ = loads(synthetic(seen_twice + in_two_places))

    assert result["C. Petracca"]["minutes_seen"] == pytest.approx(20 / 60, abs=0.05)   # not 40 s
    assert "C. Oliver" not in result


def test_a_heatmap_is_hottest_where_the_player_stood_with_the_attack_up(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    import cv2

    from footylab.objects import replay

    # attacking -x and standing at x = -50: 50 m towards their own forward line, so in the top half of the image
    forward = {"angle": "side", "track_id": 1, "team": "Melbourne", "number": "5", "path": lambda t: (-50.0, 0.0)}
    con = synthetic([forward], attack_sign=-1)
    _, paths = loads(con)

    out = players.render_heatmap(con, MATCH, paths[("Melbourne", "5")], "Melbourne", "C. Petracca", LENGTH, WIDTH,
                                 tmp_path / "heat.png")

    picture = cv2.imread(str(out)).astype(int)
    to_board, _ = replay.board_transform(LENGTH, WIDTH)
    (expected_x, expected_y), = to_board([50.0, 0.0])
    plain = replay.draw_ground(LENGTH, WIDTH, to_board, replay.board_transform(LENGTH, WIDTH)[1]).astype(int)
    change = np.abs(picture - plain).sum(axis=2)
    change[:100] = 0                                    # ignore the title text
    hottest_y, hottest_x = np.unravel_index(change.argmax(), change.shape)
    assert abs(hottest_x - expected_x) < 15 and abs(hottest_y - expected_y) < 15
    assert hottest_y < picture.shape[0] / 2


def test_a_track_the_transactions_put_away_from_the_ball_loses_its_number():
    # track 1 reads as #5 (Petracca, person 1), but each time Petracca is coded with the ball, the ball is with
    # another Melbourne player 40 m away: the number was misread, and the track stays unnamed
    misread = {"angle": "side", "track_id": 1, "team": "Melbourne", "number": "5", "path": lambda t: (0.0, 0.0)}
    carrier = {"angle": "side", "track_id": 2, "team": "Melbourne", "number": None, "path": lambda t: (40.0, 0.0)}
    opponent = {"angle": "side", "track_id": 3, "team": "GWS GIANTS", "number": None, "path": lambda t: (45.0, 5.0)}
    away = [(5.0, "Melbourne", 1, 40.0, 0.0), (12.0, "Melbourne", 1, 40.0, 0.0)]
    at_the_ball = [(5.0, "Melbourne", 1, 0.0, 0.0), (12.0, "Melbourne", 1, 0.0, 0.0)]

    vetoed, _ = loads(synthetic([misread, carrier, opponent], transactions=away))
    kept, _ = loads(synthetic([misread, carrier, opponent], transactions=at_the_ball))

    assert "C. Petracca" not in vetoed
    assert "C. Petracca" in kept
