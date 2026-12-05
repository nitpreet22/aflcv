"""Chain replays render the video beside the board, over a synthetic chain and a test-pattern video."""

from __future__ import annotations

import subprocess

import duckdb
import numpy as np
import pytest

MATCH = 1


def synthetic_chain(video_path):
    con = duckdb.connect()
    con.execute("CREATE TABLE chains (match_id BIGINT, chain_id BIGINT, period INTEGER, start_secs DOUBLE, end_secs DOUBLE, "
                "team VARCHAR, opponent VARCHAR, outcome VARCHAR, final_trx_id BIGINT, points INTEGER)")
    con.execute("CREATE TABLE events (match_id BIGINT, period INTEGER, period_secs DOUBLE, squad_name VARCHAR, fullname VARCHAR, "
                "statistic_code VARCHAR, zone_logical_afl VARCHAR, truex DOUBLE, truey DOUBLE, pressure_level VARCHAR, "
                "match_trx_id BIGINT, final_trx_id BIGINT)")
    con.execute("CREATE TABLE stat_codes (code VARCHAR, name VARCHAR)")
    con.execute("CREATE TABLE matches (match_id BIGINT, home_squad VARCHAR, away_squad VARCHAR)")
    con.execute("CREATE TABLE sync_offsets (match_id BIGINT, period INTEGER, offset_s DOUBLE)")
    con.execute("CREATE TABLE attack_directions (match_id BIGINT, period BIGINT, team VARCHAR, attack_sign INTEGER)")
    con.execute("CREATE TABLE ground_players (match_id BIGINT, video_s DOUBLE, track_id INTEGER, role VARCHAR, team VARCHAR, "
                "x DOUBLE, y DOUBLE)")
    con.execute("INSERT INTO chains VALUES (1, 7, 1, 1, 2, 'Melbourne', 'GWS GIANTS', 'goal', 50, 6)")
    con.executemany("INSERT INTO events VALUES (1, 1, ?, 'Melbourne', ?, ?, 'F50', ?, 0, NULL, ?, 50)", [
        [1.0, "Jack Viney", "HBEF", 10.0, 1], [2.0, "Kade Chandler", "GOAL", 40.0, 2]])
    con.executemany("INSERT INTO stat_codes VALUES (?, ?)", [["HBEF", "Handball Effective"], ["GOAL", "Goal"]])
    con.execute("INSERT INTO matches VALUES (1, 'Melbourne', 'GWS GIANTS')")
    con.execute("INSERT INTO sync_offsets VALUES (1, 1, 0.0)")
    con.executemany("INSERT INTO attack_directions VALUES (1, 1, ?, ?)", [["Melbourne", 1], ["GWS GIANTS", -1]])
    rows = []
    for step in range(40):
        t = step / 10
        rows += [[1, t, 1, "player", "Melbourne", 10.0 + 10 * t, 0.0], [1, t, 2, "player", "GWS GIANTS", 14.0, 3.0],
                 [1, t, 3, "umpire", "umpire", 0.0, 0.0]]
    con.executemany("INSERT INTO ground_players VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return con


def test_a_chain_replay_has_every_frame_and_lists_its_transactions(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    from footylab.media import find_ffmpeg
    from footylab.objects import replay

    video = tmp_path / "test.mp4"
    subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25:duration=5",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    con = synthetic_chain(video)

    result = replay.render(con, MATCH, 7, {"path": str(video), "angle_offset_s": 0.0, "width": 320, "height": 180},
                           160.0, 141.0, tmp_path / "chain.mp4", before_s=0.5, after_s=0.5)

    assert result["transactions"] == 2 and result["located"] == 2 and result["outcome"] == "goal"
    assert result["frames"] in (49, 50)             # 1 s of chain plus 0.5 s each side at 25 fps (ffmpeg may drop the last)
    frame = subprocess.run([find_ffmpeg(), "-v", "error", "-ss", "1.2", "-i", str(tmp_path / "chain.mp4"), "-frames:v", "1",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    picture = np.frombuffer(frame, np.uint8).reshape(replay.FRAME[1], replay.FRAME[0], 3)
    board = picture[:, replay.VIDEO[0]:].astype(int)
    # the board shows a Melbourne dot (blue) and a GWS dot (orange) on the grass
    assert (np.abs(board - replay.HOME_BGR).sum(axis=2) < 60).sum() > 30
    assert (np.abs(board - replay.AWAY_BGR).sum(axis=2) < 60).sum() > 30
