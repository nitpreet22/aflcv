"""Teams with no club-specific training: the colour descriptor, which way the transactions' x runs, and
naming two colour groups from the rucks' starting positions, then carrying them to a camera that renders
colour differently."""

from __future__ import annotations

import numpy as np
import pytest

from footylab.objects.team import Bounce, transaction_x_sign


def person_on_turf(shirt_bgr, shorts_bgr, turf_bgr, seed=0):
    """A 60 px tall person (shirt over shorts) on noisy turf, and their box."""
    rng = np.random.default_rng(seed)
    image = np.clip(rng.normal(turf_bgr, 4, (200, 200, 3)), 0, 255).astype(np.uint8)
    image[70:100, 92:108] = shirt_bgr
    image[100:130, 92:108] = shorts_bgr
    return image, (90, 70, 110, 130)


def similarity(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def test_the_colour_descriptor_tells_kits_apart_however_the_camera_renders_the_turf():
    pytest.importorskip("cv2")
    from footylab.objects.team import person_colour

    turf, darker_turf = (60, 140, 70), (45, 105, 55)
    orange = person_colour(*person_on_turf((40, 110, 240), (235, 235, 235), turf))
    navy = person_colour(*person_on_turf((90, 40, 30), (80, 35, 25), turf))
    darker = 0.75  # the same orange player through a darker camera
    orange_dark = person_colour(*person_on_turf(tuple(darker * v for v in (40, 110, 240)),
                                                tuple(darker * v for v in (235, 235, 235)), darker_turf, seed=1))

    assert orange[0] > 0.6                       # most of the box is the person, not turf
    assert similarity(orange, orange_dark) > similarity(orange, navy) + 0.3


def test_the_transactions_x_runs_whichever_way_people_crowd_at_located_transactions():
    rows = [{"role": "player", "video_s": 10.0, "ground_x": 45.0 + i, "ground_y": 0.0} for i in range(6)]
    rows += [{"role": "player", "video_s": 10.0, "ground_x": -10.0, "ground_y": 0.0}]

    assert transaction_x_sign([(10.0, 49.0)], rows) == 1
    assert transaction_x_sign([(10.02, -49.0)], rows) == -1
    with pytest.raises(ValueError):
        transaction_x_sign([(30.0, 49.0)], rows)     # nobody tracked then


def two_camera_window(defends_left="Orange", seconds=8.0, fps=10, seed=0):
    """Twelve players (six a team) and an umpire, seen by a side camera (big boxes) and a behind-goal camera
    whose colour rendering swaps what the teams look like; rucks in the ten-metre circle before a bounce
    at 2 s, Orange's on the L half when Orange defend L."""
    rng = np.random.default_rng(seed)
    looks = {"side": {"Orange": np.r_[1.0, 0.0, 0.0], "Navy": np.r_[0.0, 1.0, 0.0], "umpire": np.r_[0.0, 0.0, 1.0]},
             "behind_left": {"Orange": np.r_[0.0, 1.0, 0.3], "Navy": np.r_[1.0, 0.0, 0.3], "umpire": np.r_[0.3, 0.3, 1.0]}}
    orange_ruck_x = -1.5 if defends_left == "Orange" else 1.5
    people = [("Orange", "player", (orange_ruck_x, 0.0)), ("Navy", "player", (-orange_ruck_x, 0.0)),
              ("umpire", "umpire", (10.0, 12.0))]  # clear of others: matches need nobody else near
    people += [(team, "player", (x, y)) for team, x in (("Orange", -40.0), ("Navy", 40.0)) for y in (-30.0, -15.0, 0.0, 15.0, 30.0)]
    rows, truth = [], []
    for step in range(int(seconds * fps)):
        t = step / fps
        for person, (team, role, (x, y)) in enumerate(people):
            drift = 0.0 if t < 2.0 else 0.5 * (t - 2.0) * (1 if person % 2 else -1)
            for angle, height in (("side", 80.0), ("behind_left", 35.0)):
                gx, gy = np.r_[x + drift, y] + rng.normal(0, 0.4, 2)
                rows.append({"angle": angle, "video_s": round(t, 2), "role": role, "track_id": person + 1,
                             "x1": 0.0, "y1": 0.0, "x2": 20.0, "y2": height, "ground_x": gx, "ground_y": gy,
                             "colour": (looks[angle][team] + rng.normal(0, 0.15, 3)).tolist()})
                truth.append(team)
    return rows, truth


@pytest.mark.parametrize("defends_left", ["Orange", "Navy"])
def test_rucks_name_the_colour_groups_and_correspondences_carry_them_to_another_camera(defends_left):
    pytest.importorskip("sklearn")
    from footylab.objects.team import assign_teams

    rows, truth = two_camera_window(defends_left)
    other = "Navy" if defends_left == "Orange" else "Orange"

    calls = assign_teams(rows, [Bounce(2.0, defends_left=defends_left)], ("Navy", "Orange"))

    for angle in ("side", "behind_left"):
        indices = [i for i, row in enumerate(rows) if row["angle"] == angle]
        right = np.mean([calls[i][0] == truth[i] for i in indices])
        assert right > 0.95, (angle, right)
    rucks = [i for i, row in enumerate(rows) if row["angle"] == "side" and row["track_id"] in (1, 2) and row["video_s"] < 1.5]
    assert {calls[i][0] for i in rucks if rows[i]["ground_x"] < 0} == {defends_left}
    assert {calls[i][0] for i in rucks if rows[i]["ground_x"] > 0} == {other}


def drop_team_on_camera(rows, truth, angle, team):
    """The window without one team on one camera: that camera then only ever matches the other team."""
    kept = [i for i in range(len(rows)) if not (rows[i]["angle"] == angle and truth[i] == team)]
    return [rows[i] for i in kept], [truth[i] for i in kept]


def learn(windows, defends_left="Orange"):
    from footylab.objects.team import MatchContext, Window, learn_teams

    attack = {"Orange": 1, "Navy": -1} if defends_left == "Orange" else {"Orange": -1, "Navy": 1}  # +x attackers defend L
    context = MatchContext(("Navy", "Orange"), {1: attack}, x_sign=1)
    return learn_teams(lambda: iter([Window(rows, bounces) for rows, _, bounces in windows]), context)


def test_a_camera_that_sees_one_team_per_window_learns_both_when_windows_are_pooled():
    pytest.importorskip("sklearn")
    from footylab.objects.team import call_teams

    first = (*drop_team_on_camera(*two_camera_window(seed=1), "behind_left", "Navy"), [(1, 2.0)])
    second = (*drop_team_on_camera(*two_camera_window(seed=2), "behind_left", "Orange"), [(1, 2.0)])

    alone = learn([first])
    pooled = learn([first, second])

    assert "behind_left" not in alone.cameras        # one team only: no classifier rather than a wrong one
    assert "behind_left" in pooled.cameras
    for rows, truth, _ in (first, second):
        calls = call_teams(rows, pooled)
        on_camera = [i for i, row in enumerate(rows) if row["angle"] == "behind_left"]
        assert np.mean([calls[i][0] == truth[i] for i in on_camera]) > 0.95


def test_a_camera_without_both_teams_gets_no_calls_instead_of_one_wrong_team():
    pytest.importorskip("sklearn")
    from footylab.objects.team import call_teams

    rows, truth = drop_team_on_camera(*two_camera_window(seed=3), "behind_left", "Navy")

    calls = call_teams(rows, learn([(rows, truth, [(1, 2.0)])]))

    assert not any(i in calls for i, row in enumerate(rows) if row["angle"] == "behind_left")
    assert any(i in calls for i, row in enumerate(rows) if row["angle"] == "side")


def test_a_window_with_no_rucks_seen_is_named_from_another_windows_bounce():
    pytest.importorskip("sklearn")
    from footylab.objects.team import call_teams

    with_bounce = (*two_camera_window(seed=4), [(1, 2.0)])
    without = (*two_camera_window(seed=5), [])              # no bounce in this window

    models = learn([with_bounce, without])

    rows, truth, _ = without
    calls = call_teams(rows, models)
    assert np.mean([calls[i][0] == truth[i] for i, row in enumerate(rows) if row["angle"] == "side"]) > 0.95
