"""Players, umpires and the ball: tracked per camera and placed on the ground."""

from __future__ import annotations

import numpy as np
import pytest

from footylab.ground.track import GroundTimeline
from footylab.keypoints.geometry import project

# A camera behind the L goal (as in test_keypoints), scaled to a 320x180 test video.
CAMERA = np.diag([1 / 6, 1 / 6, 1]) @ np.array([[6.164, -16.81, 772.6], [0.0684, -0.0935, 586.95], [0.00777, -0.00083, 1.0]])


def fake_detector(sv):
    """A player walking along the ground, a still umpire, and two ball candidates."""
    frame_number = {"n": 0}

    def detect(image):
        n = frame_number["n"]
        frame_number["n"] += 1
        feet = project(CAMERA, [[-20.0 + n, 10.0], [5.0, -5.0]])[0]
        boxes = [[x - 3, y - 12, x + 3, y] for x, y in feet] + [[150, 60, 153, 63], [200, 80, 203, 83]]
        detections = sv.Detections(xyxy=np.array(boxes, float), confidence=np.array([0.9, 0.8, 0.3, 0.6]),
                                   class_id=np.array([4, 6, 1, 1]))
        detections.data["role"] = np.array(["player", "umpire", "ball", "ball"])
        return detections

    return detect


def test_a_camera_tracks_people_keeps_the_best_ball_and_places_feet_on_the_ground(synced_match):
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    from footylab.ground.runner import read_frames
    from footylab.objects.track import objects_in_window, save_objects, track_camera

    con, tmp_path = synced_match
    video = tmp_path / "angle.mp4"
    timeline = GroundTimeline([0.0, 0.5, 1.0], [CAMERA] * 3, 320, 180)  # a ground track sampled twice a second

    rows = track_camera(read_frames(video, 0.0, 1.0, 10, 320, 180), fake_detector(sv), timeline, fps=10)

    players = [row for row in rows if row["role"] == "player"]
    assert len(players) == 10 and len({row["track_id"] for row in players}) == 1 and players[0]["track_id"] is not None
    assert (players[3]["ground_x"], players[3]["ground_y"]) == pytest.approx((-17.0, 10.0), abs=0.05)  # walked 3 m
    balls = [row for row in rows if row["role"] == "ball"]
    assert len(balls) == 10 and all(row["confidence"] == 0.6 for row in balls)

    summary = save_objects(con, 900001, "side", 0.0, 1.0, rows)
    assert summary["tracks"] == 2 and summary["ball_frames"] == 10 and summary["on_ground"] == 1.0
    assert len(objects_in_window(con, 900001, 0.0, 1.0)) == len(rows)


def test_review_video_shows_the_camera_over_a_ground_map(synced_match):
    sv = pytest.importorskip("supervision")
    pytest.importorskip("trackers")
    pytest.importorskip("cv2")
    from footylab.ground.runner import prepare, read_frames
    from footylab.media import probe
    from footylab.objects import review
    from footylab.objects.track import save_objects, track_camera

    con, tmp_path = synced_match
    timeline = GroundTimeline([0.0, 0.5, 1.0], [CAMERA] * 3, 320, 180)
    rows = track_camera(read_frames(tmp_path / "angle.mp4", 0.0, 1.0, 10, 320, 180), fake_detector(sv), timeline, fps=10)
    save_objects(con, 900001, "side", 0.0, 1.0, rows)
    plan = prepare(con, 900001, ("side",))

    result = review.render(con, 900001, {"label": "test", "start_s": 0.0, "end_s": 1.0}, plan, 160.0, 141.0,
                           tmp_path / "review.mp4", fps=10, angles=("side",))

    info = probe(tmp_path / "review.mp4")
    assert result["frames"] == 10 and info.width == review.TILE[0]


def synthetic_rows(seconds=4.0, fps=10, noise_m=1.0, seed=0):
    """Five players walking in straight lines, seen by three cameras with noise and dropouts."""
    rng = np.random.default_rng(seed)
    starts = np.array([[-40.0, 0.0], [-10.0, 20.0], [0.0, 0.0], [15.0, -25.0], [50.0, 10.0]])
    velocities = np.array([[3.0, 0.0], [0.0, -2.0], [1.0, 1.0], [-2.0, 0.0], [0.0, 3.0]])
    rows = []
    for step in range(int(seconds * fps)):
        t = step / fps
        for player, (start, velocity) in enumerate(zip(starts, velocities)):
            for angle in ("behind_left", "behind_right", "side"):
                if rng.random() < 0.15:  # this camera misses this player this frame
                    continue
                x, y = start + velocity * t + rng.normal(0, noise_m, 2)
                rows.append({"video_s": t, "angle": angle, "role": "player", "ground_x": x, "ground_y": y,
                             "player": player})
    return rows


def test_cameras_views_of_one_player_merge_into_one_person():
    from footylab.objects.fuse import merge_moment

    detections = [{"index": 0, "angle": "behind_left", "role": "player", "x": 10.0, "y": 5.0},
                  {"index": 1, "angle": "behind_right", "role": "player", "x": 11.5, "y": 4.0},
                  {"index": 2, "angle": "side", "role": "umpire", "x": 10.5, "y": 5.5},
                  {"index": 3, "angle": "behind_right", "role": "player", "x": 30.0, "y": -20.0}]

    groups = merge_moment(detections)

    assert sorted(sorted(group.members) for group in groups) == [[0, 1, 2], [3]]
    together = next(group for group in groups if len(group.members) == 3)
    assert together.role == "player" and np.allclose(together.position, [32 / 3, 14.5 / 3])


def test_each_player_keeps_one_ground_track_id_through_noise_and_dropouts():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import fuse

    rows = synthetic_rows()

    fused = fuse(rows)

    ids_per_player = {}
    for person in fused:
        if person["track_id"] is None:
            continue
        players = {rows[i]["player"] for i in person["members"]}
        assert len(players) == 1  # a merged person is one real player
        ids_per_player.setdefault(players.pop(), set()).add(person["track_id"])
    assert sorted(len(ids) for ids in ids_per_player.values()) == [1] * 5
    confirmed = [p for p in fused if p["track_id"] is not None]
    assert np.mean([p["cameras"] >= 2 for p in confirmed]) > 0.9  # each camera misses 15% of sightings at random
    assert len({p["track_id"] for p in confirmed if p["video_s"] == max(r["video_s"] for r in rows)}) == 5


def test_in_a_pack_no_person_holds_two_detections_from_one_camera():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import fuse

    rng = np.random.default_rng(5)
    pack = np.array([[0.0, 0.0], [1.5, 0.5], [-1.0, 1.5], [0.5, -1.5], [2.5, -1.0], [-2.0, -0.5]])  # within 5 m
    offsets = {"behind_left": np.array([0.0, 1.2]), "behind_right": np.array([1.5, 0.3]), "side": np.zeros(2)}
    rows = []
    for step in range(30):  # 3 s at 10 fps, the pack drifting slowly
        t = step / 10
        for player, spot in enumerate(pack):
            for angle, offset in offsets.items():
                gx, gy = spot + [0.5 * t, 0.0] + offset + rng.normal(0, 0.7, 2)
                rows.append({"video_s": t, "angle": angle, "role": "player", "track_id": player + 1,
                             "ground_x": gx, "ground_y": gy, "player": player})

    fused = fuse(rows)

    for person in fused:
        cameras = [rows[index]["angle"] for index in person["members"]]
        assert len(cameras) == len(set(cameras)), (person["video_s"], person["members"])


def test_opponents_crossing_paths_keep_their_own_ids_because_their_teams_differ():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import fuse

    rng = np.random.default_rng(3)
    rows = []
    for step in range(40):  # 4 s at 10 fps; they pass within half a metre of each other at 2 s
        t = step / 10
        for player, (x, y, team) in enumerate(((-6 + 3 * t, 0.0, "Melbourne"), (6 - 3 * t, 0.4, "GWS GIANTS"))):
            for angle in ("behind_left", "behind_right"):
                gx, gy = np.array([x, y]) + rng.normal(0, 0.6, 2)
                rows.append({"video_s": t, "angle": angle, "role": "player", "track_id": None, "ground_x": gx,
                             "ground_y": gy, "team": team, "player": player})  # team as stored by objects teams

    fused = fuse(rows, use_teams=True)

    ids = {}
    for person in fused:
        if person["track_id"] is not None:
            for index in person["members"]:
                ids.setdefault(rows[index]["player"], set()).add(person["track_id"])
    assert ids[0].isdisjoint(ids[1])                              # nobody's id passed to the opponent
    assert {person["team"] for person in fused if person["track_id"]} == {"Melbourne", "GWS GIANTS"}


def test_a_ground_person_takes_the_most_common_team_of_their_detections_without_the_gate():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import fuse

    rows = []
    for step in range(20):
        t = step / 10
        for angle, team in (("behind_left", "Melbourne"), ("behind_right", "Melbourne"),
                            ("side", "GWS GIANTS" if step % 4 == 0 else "Melbourne")):  # one camera misreads now and then
            rows.append({"video_s": t, "angle": angle, "role": "player", "track_id": 1, "ground_x": 10.0 + t,
                         "ground_y": 5.0, "team": team})

    fused = fuse(rows)

    assert {person["team"] for person in fused if person["track_id"] is not None} == {"Melbourne"}
    assert all(person["cameras"] == 3 for person in fused if person["track_id"] is not None)  # no team gate: all merge


def test_a_close_pair_is_matched_even_when_others_are_too_far_to_match():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import _match

    # Pairing (0,0) with (1,0) leaves (0,-20) with (0,20), 40 m; the swap totals ~40.0 m. Both swapped
    # pairs are beyond the gate, so solving on raw distances would lose the 1 m pair.
    pairs = _match(np.array([[0.0, 0.0], [0.0, -20.0]]), np.array([[1.0, 0.0], [0.0, 20.0]]), 6.0)

    assert pairs == [(0, 0)]


def test_two_cameras_views_merged_before_stay_merged_when_someone_else_comes_slightly_closer():
    pytest.importorskip("scipy")
    from footylab.objects.fuse import fuse

    rows = []
    for step in range(20):  # 2 s; player A seen by both cameras, teammate B only by behind_right
        t = step / 10
        b_x = 8.0 if t < 1.5 else 1.1   # B walks up beside A; the cameras' views of A stay 1.5 m apart
        rows.append({"video_s": t, "angle": "behind_left", "role": "player", "track_id": 1, "ground_x": 0.0,
                     "ground_y": 0.0, "who": "A"})
        rows.append({"video_s": t, "angle": "behind_right", "role": "player", "track_id": 7, "ground_x": 1.5,
                     "ground_y": 0.0, "who": "A"})
        rows.append({"video_s": t, "angle": "behind_right", "role": "player", "track_id": 8, "ground_x": b_x,
                     "ground_y": 0.0, "who": "B"})

    fused = fuse(rows)

    for person in fused:
        assert len({rows[m]["who"] for m in person["members"]}) == 1, (person["video_s"], person["members"])


def test_reprojecting_places_detections_through_the_current_ground_track():
    from footylab.ground.track import GroundTimeline
    from footylab.keypoints.geometry import fit_homography, project
    from footylab.objects.track import ground_positions

    ground = np.array([[-80.0, 30.0], [-80.0, -30.0], [0.0, -25.0], [0.0, 25.0]])
    image = np.array([[300.0, 1000.0], [1620.0, 1000.0], [1250.0, 300.0], [670.0, 300.0]])
    recalibrated = fit_homography(ground, image + [12.0, -8.0])  # the refined fit sits a little differently
    timeline = GroundTimeline([0.0, 1.0], [recalibrated, recalibrated], 1920, 1080)
    feet = np.array([[900.0, 700.0], [1200.0, 500.0]])
    rows = [{"video_s": 0.5, "role": "player", "x1": x - 10, "y1": y - 60, "x2": x + 10, "y2": y} for x, y in feet]

    positions = ground_positions(rows, timeline)

    expected, _ = project(np.linalg.inv(recalibrated), feet)
    assert np.allclose(np.array(positions, dtype=float), expected, atol=0.01)
