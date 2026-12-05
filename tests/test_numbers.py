"""Jersey numbers: per-track identities from reads, and fusion keeping a ground track to one number."""

from __future__ import annotations

import numpy as np
import pytest

from footylab.objects.numbers import back_crop, crops_to_read, import_reads, parse_number, track_identities

ROSTER = {("Melbourne", "13"): "C. Oliver", ("Melbourne", "43"): "J. Henderson", ("GWS GIANTS", "8"): "C. Ward"}


def side_track(track_id, seconds, team="Melbourne", start=0.0):
    """One side-camera image track sampled at 1 fps: object_tracks-like rows."""
    return [{"angle": "side", "video_s": start + s, "track_id": track_id, "role": "player", "team": team,
             "x1": 0, "y1": 0, "x2": 40, "y2": 100} for s in range(seconds)]


def reads_for(track_id, numbers, probability=0.95, start=0.0):
    """Reads for one track, one per second; None means nothing legible that second."""
    return [{"angle": "side", "video_s": start + s, "track_id": track_id, "number": number or "",
             "probability": probability} for s, number in enumerate(numbers)]


def test_a_track_read_twice_gets_its_number_on_every_detection():
    rows = side_track(1, 6)
    reads = reads_for(1, [None, "13", None, "13", None, None])

    assert track_identities(rows, reads, ROSTER) == [("Melbourne", "13")] * 6


def test_one_read_is_not_enough_and_weak_reads_dont_count():
    rows = side_track(1, 4) + side_track(2, 4)
    reads = reads_for(1, ["13", None, None, None]) + reads_for(2, ["13", "13", None, None], probability=0.5)

    assert track_identities(rows, reads, ROSTER) == [None] * 8


def test_a_number_not_on_the_teams_line_up_is_dropped():
    rows = side_track(1, 4)
    reads = reads_for(1, ["8", "8", "8", "8"])    # 8 is a GWS number; this track is Melbourne

    assert track_identities(rows, reads, ROSTER) == [None] * 4
    assert track_identities(rows, reads, roster=None) == [("Melbourne", "8")] * 4   # no line-up: kept


def test_a_track_whose_number_changes_splits_halfway_between_the_reads():
    rows = side_track(1, 8)
    reads = reads_for(1, ["13", "13", None, None, None, "43", "43", None])

    identities = track_identities(rows, reads, ROSTER)

    assert identities[:4] == [("Melbourne", "13")] * 4    # nearest read in time: 1 s (13) vs 5 s (43)
    assert identities[4:] == [("Melbourne", "43")] * 4


def test_reader_answers_parse_to_a_number_or_nothing():
    assert parse_number("13") == "13" and parse_number(" 07.") == "7"
    assert parse_number("none") == "" and parse_number("") == ""


def test_only_big_tracked_side_players_are_read_once_a_second():
    rows = [{"angle": "side", "video_s": 10.0 + step / 10, "track_id": 1, "role": "player",
             "x1": 0, "y1": 0, "x2": 30, "y2": height} for step in range(25) for height in (80, 40)]
    rows += [{"angle": "behind_left", "video_s": 10.0, "track_id": 2, "role": "player", "x1": 0, "y1": 0, "x2": 30, "y2": 90}]

    chosen = crops_to_read(rows, start_s=10.0)

    assert [(round(r["video_s"], 1), r["y2"]) for r in chosen] == [(10.0, 80), (11.0, 80), (12.0, 80)]


def test_the_behind_goal_cameras_are_read_only_when_asked():
    rows = [{"angle": angle, "video_s": 10.0, "track_id": 1, "role": "player", "x1": 0, "y1": 0, "x2": 30, "y2": 70}
            for angle in ("side", "behind_left", "behind_right")]

    assert [r["angle"] for r in crops_to_read(rows, start_s=10.0)] == ["side"]
    assert [r["angle"] for r in crops_to_read(rows, start_s=10.0, angles=("side", "behind_left", "behind_right"))] == [
        "side", "behind_left", "behind_right"]


def test_the_back_crop_is_the_upper_middle_of_the_box_with_some_margin():
    image = np.zeros((200, 200, 3), np.uint8)
    crop = back_crop(image, {"x1": 50, "y1": 50, "x2": 90, "y2": 150})

    assert crop.shape[:2] == (48, 52)    # 12%-60% of 100 px tall; 40 px wide plus 15% each side


def test_imported_reads_take_their_time_and_track_from_the_crop_list(tmp_path):
    (tmp_path / "reads.json").write_text('{"c1": {"number": "07", "p": 0.97}, "c2": {"number": "", "p": 0.4}}')
    (tmp_path / "crops.json").write_text('[{"id": "c1", "video_s": 5.0, "track_id": 3}, '
                                         '{"id": "c2", "video_s": 6.0, "track_id": 3}, {"id": "c3", "video_s": 7.0, "track_id": 3}]')

    reads = import_reads(tmp_path / "reads.json", tmp_path / "crops.json")

    assert reads == [{"angle": "side", "video_s": 5.0, "track_id": 3, "number": "7", "probability": 0.97},
                     {"angle": "side", "video_s": 6.0, "track_id": 3, "number": "", "probability": 0.4}]


def test_imported_reads_keep_each_crops_own_camera(tmp_path):
    (tmp_path / "reads.json").write_text('{"b1": {"number": "25", "p": 0.99}, "s1": {"number": "8", "p": 0.95}}')
    (tmp_path / "crops.json").write_text('[{"id": "b1", "angle": "behind_left", "video_s": 1.0, "track_id": 4}, '
                                         '{"id": "s1", "video_s": 2.0, "track_id": 5}]')

    reads = import_reads(tmp_path / "reads.json", tmp_path / "crops.json")

    assert [(r["angle"], r["number"]) for r in reads] == [("behind_left", "25"), ("side", "8")]


def test_a_ground_track_never_follows_its_camera_track_onto_a_player_with_another_number():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import fuse

    # The side camera's tracker follows player 0 for 2 s, then passes its id to player 1, 6 m away (within
    # KEEP_M, so without numbers the ground track would follow the image track id onto player 1). Player 0
    # goes out of view at that moment (behind a pack); player 1 appears in the behind camera then.
    rows, identities = [], []
    for step in range(40):
        t = step / 10
        if t < 2:
            rows.append({"video_s": t, "angle": "behind_left", "role": "player", "track_id": 7, "ground_x": 0.0,
                         "ground_y": 0.0, "player": 0})
            identities.append(None)
        else:
            rows.append({"video_s": t, "angle": "behind_left", "role": "player", "track_id": 8, "ground_x": 6.0,
                         "ground_y": 0.0, "player": 1})
            identities.append(None)
        who, x = (0, 0.3) if t < 2 else (1, 6.3)
        rows.append({"video_s": t, "angle": "side", "role": "player", "track_id": 9, "ground_x": x,
                     "ground_y": 0.0, "player": who})
        identities.append(("Melbourne", "13") if who == 0 else ("Melbourne", "43"))

    fused = fuse(rows, identities=identities)

    ids_of = {0: set(), 1: set()}
    for person in fused:
        if person["track_id"] is not None:
            for index in person["members"]:
                ids_of[rows[index]["player"]].add(person["track_id"])
    assert len(ids_of[0]) == 1 and ids_of[0].isdisjoint(ids_of[1])   # player 0 kept one id; it never passed on
    numbers_of = {rows[m]["player"]: p["identity"] for p in fused if p["identity"] for m in p["members"]}
    assert numbers_of == {0: ("Melbourne", "13"), 1: ("Melbourne", "43")}


def test_joining_by_number_never_puts_two_detections_from_one_camera_in_one_person():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import join_by_identity

    rows = [{"angle": "behind_left"}, {"angle": "side"}, {"angle": "behind_left"}]
    fused = [{"video_s": 1.0, "track_id": 1, "identity": ("Melbourne", "13"), "members": [0], "cameras": 1, "x": 0.0, "y": 0.0},
             {"video_s": 1.0, "track_id": 2, "identity": ("Melbourne", "13"), "members": [1], "cameras": 1, "x": 2.0, "y": 0.0},
             {"video_s": 1.0, "track_id": 3, "identity": ("Melbourne", "13"), "members": [2], "cameras": 1, "x": 1.0, "y": 0.0}]

    joined = join_by_identity(fused, rows)

    named = [p for p in joined if p["identity"] is not None]
    assert len(named) == 1 and sorted(named[0]["members"]) == [0, 1]   # two cameras' views of one player joined
    assert [p["members"] for p in joined if p["identity"] is None] == [[2]]   # the second behind_left one is someone else


def test_line_up_names_are_linked_to_the_players_in_the_transactions():
    import duckdb

    from footylab.objects.numbers import load_roster, save_roster

    con = duckdb.connect()
    con.execute("CREATE TABLE events (match_id BIGINT, squad_name VARCHAR, fullname VARCHAR, person_id BIGINT)")
    con.executemany("INSERT INTO events VALUES (1, ?, ?, ?)", [
        ["Melbourne", "Clayton Oliver", 11], ["Melbourne", "Max Gawn", 12],
        ["GWS GIANTS", "Tom Green", 21], ["GWS GIANTS", "Toby Greene", 22],
        ["Melbourne", "Jake Smith", 31], ["Melbourne", "Ben Smith", 32]])     # two Smiths: told apart by initial

    stored = save_roster(con, 1, [
        {"team": "Melbourne", "number": "13", "player": "C. Oliver"},
        {"team": "Melbourne", "number": "11", "player": "Max Gawn"},
        {"team": "GWS GIANTS", "number": "12", "player": "T. Green"},        # not Toby Greene
        {"team": "Melbourne", "number": "20", "player": "B. Smith"},
        {"team": "GWS GIANTS", "number": "44", "player": "J. Buckley"}])     # not in the transactions

    assert stored["linked"] == 4 and stored["unlinked"] == ["J. Buckley"]
    linked = dict(con.execute("SELECT number, person_id FROM rosters").fetchall())
    assert linked == {"13": 11, "11": 12, "12": 21, "20": 32, "44": None}
    assert load_roster(con, 1)[("Melbourne", "13")] == "C. Oliver"


def test_a_back_crop_owns_its_pixels_so_the_frame_can_be_freed():
    # a view would keep the whole frame alive for as long as the crop waits to be read (a 1080p frame per crop)
    image = np.zeros((1080, 1920, 3), np.uint8)

    crop = back_crop(image, {"x1": 50, "y1": 50, "x2": 90, "y2": 150})

    assert not np.shares_memory(crop, image)
