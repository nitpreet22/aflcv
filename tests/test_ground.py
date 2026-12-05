"""Ground tracks: one frame's fit from keypoint predictions, and correcting a camera's fits over time."""

from __future__ import annotations

import numpy as np
import pytest

from footylab.ground.track import GroundFit, correct_track, fit_frame, in_ground_names
from footylab.keypoints.geometry import project, reprojection_errors
from footylab.keypoints.schema import ground_keypoints, swap_wings, turn_half_round

# A camera behind the L goal, roughly as at the MCG: ground metres -> 1920x1080 pixels (as in test_keypoints).
BEHIND_LEFT = np.array([[6.164, -16.81, 772.6], [0.0684, -0.0935, 586.95], [0.00777, -0.00083, 1.0]])
WIDTH, HEIGHT = 1920, 1080
SCHEMA = ground_keypoints(160.0, 141.0)
NAMES = [point.name for point in SCHEMA]
GROUND = np.array([[point.x, point.y] for point in SCHEMA])


def predictions(homography=BEHIND_LEFT, noise_px=1.0, seed=0):
    """What a good model would output: every keypoint in view, confident, a pixel or so off."""
    pixels, in_front = project(homography, GROUND)
    pixels = pixels + np.random.default_rng(seed).normal(0, noise_px, pixels.shape)
    in_view = in_front & (pixels[:, 0] >= 0) & (pixels[:, 0] < WIDTH) & (pixels[:, 1] >= 0) & (pixels[:, 1] < HEIGHT)
    return np.c_[pixels, np.where(in_view, 0.95, 0.05)]


def panned(dx_px):
    return np.array([[1, 0, dx_px], [0, 1, 0], [0, 0, 1]]) @ BEHIND_LEFT


def test_a_frame_fits_its_camera_and_votes_out_a_wrong_keypoint():
    points = predictions()
    wrong = int(np.flatnonzero(points[:, 2] > 0.5)[0])
    points[wrong, :2] += 250

    fit = fit_frame(points, GROUND, WIDTH, HEIGHT)

    assert fit.source == "fit" and fit.rms_px < 3
    assert fit.inliers == int((points[:, 2] > 0.5).sum()) - 1
    good = np.arange(len(GROUND)) != wrong
    assert np.median(reprojection_errors(fit.homography, GROUND[good], project(BEHIND_LEFT, GROUND[good])[0])) < 3


def test_too_few_keypoints_or_mirrored_names_give_no_ground():
    points = predictions()
    few = points.copy()
    few[np.flatnonzero(few[:, 2] > 0.5)[5:], 2] = 0.1
    mirrored = points[[NAMES.index(swap_wings(name)) for name in NAMES]]

    assert fit_frame(few, GROUND, WIDTH, HEIGHT).problem.startswith("5 confident keypoints")
    assert fit_frame(mirrored, GROUND, WIDTH, HEIGHT).homography is None


def test_behind_right_predictions_are_turned_back_to_their_true_names():
    truth = predictions()
    as_trained = truth[[NAMES.index(turn_half_round(name)) for name in NAMES]]  # how the model names behind_right

    assert np.array_equal(in_ground_names(as_trained, NAMES, "behind_right"), truth)
    assert np.array_equal(in_ground_names(truth, NAMES, "behind_left"), truth)


def test_track_fills_a_short_gap_replaces_a_jump_and_leaves_a_long_gap_empty():
    times = [0.5 * i for i in range(14)]
    fits = [fit_frame(predictions(panned(12 * i), seed=i), GROUND, WIDTH, HEIGHT) for i in range(14)]
    fits[3] = GroundFit(None, "none", problem="zoomed in")
    fits[6] = fit_frame(predictions(panned(12 * 6 + 400), seed=6), GROUND, WIDTH, HEIGHT)  # a fit that jumps
    for i in range(9, 14):  # 2.5 s without ground: longer than MAX_GAP_S
        fits[i] = GroundFit(None, "none", problem="replay")
    fits[13] = fit_frame(predictions(panned(12 * 13), seed=13), GROUND, WIDTH, HEIGHT)

    track = correct_track(times, fits, WIDTH, HEIGHT)

    assert [fit.source for fit in track] == ["fit"] * 3 + ["interpolated"] + ["fit"] * 2 + ["interpolated"] \
        + ["fit"] * 2 + ["none"] * 4 + ["fit"]
    truth = project(panned(12 * 3), GROUND[:4])[0]
    assert np.median(np.linalg.norm(project(track[3].homography, GROUND[:4])[0] - truth, axis=1)) < 5


def test_calibrate_stores_each_moment_of_a_cameras_ground_and_projects_pixels_back(synced_match):
    from footylab.ground.runner import calibrate, ground_at, pixel_to_ground, tracked_angles

    def runner_tracked(con, start_s, end_s):
        return tracked_angles(con, 900001, start_s, end_s)

    con, _ = synced_match
    camera = np.diag([1 / 6, 1 / 6, 1]) @ BEHIND_LEFT  # the test video is 320x180, a sixth of 1920x1080
    calls = []

    def fake_model(image):
        calls.append(image.shape)
        if len(calls) in (4, 5):  # the camera zooms in for a second
            return None
        pixels, _ = project(camera, GROUND)
        return np.c_[pixels, np.where((pixels[:, 0] >= 0) & (pixels[:, 0] < 320) & (pixels[:, 1] >= 0)
                                      & (pixels[:, 1] < 180), 0.9, 0.1)]

    summary = calibrate(con, 900001, start_s=0.0, end_s=6.0, predict=fake_model, fps=2, angles=("side",))

    assert calls[0] == (180, 320, 3) and summary["side"]["frames"] == len(calls) == 12
    assert (summary["side"]["fit"], summary["side"]["interpolated"], summary["side"]["none"]) == (10, 2, 0)
    assert runner_tracked(con, 0.0, 6.0) == {"side"} and runner_tracked(con, 10.0, 20.0) == set()  # what --skip-done skips
    assert ground_at(con, 900001, "side", 1.6)[1]["source"] == "interpolated"  # frames 4 and 5: 1.5 s and 2.0 s
    homography, row = ground_at(con, 900001, "side", 0.6)
    assert row["video_s"] == 0.5 and row["source"] == "fit"
    pixel = project(camera, [[-25.0, 25.0]])[0][0]  # a centre-square corner
    assert pixel_to_ground(homography, *pixel) == (-25.0, 25.0)


def test_overlay_writes_a_review_video_of_the_cameras_side_by_side(synced_match):
    pytest.importorskip("cv2")
    from footylab.ground import overlay
    from footylab.ground.runner import calibrate
    from footylab.media import probe

    con, tmp_path = synced_match
    camera = np.diag([1 / 6, 1 / 6, 1]) @ BEHIND_LEFT

    def fake_model(image):
        pixels, _ = project(camera, GROUND)
        return np.c_[pixels, np.full(len(GROUND), 0.9)]

    calibrate(con, 900001, start_s=0.0, end_s=3.0, predict=fake_model, fps=2, angles=("side",))
    windows = [{"label": "CB 1 Q1 0:00", "start_s": 0.0, "end_s": 1.5}, {"label": "CB 2 Q1 0:02", "start_s": 2.0, "end_s": 3.0}]
    result = overlay.render(con, 900001, windows, tmp_path / "review.mp4", fps=2, angles=("side",))

    info = probe(tmp_path / "review.mp4")
    assert (result["frames"], result["windows"]) == (5, 2) and (info.width, info.height) == overlay.TILE


def test_centre_bounce_windows_surround_each_bounce_on_the_match_video_clock(monkeypatch):
    from footylab.ground import runner

    monkeypatch.setattr(runner.sync, "period_offsets", lambda con, match_id: {1: 46.43, 2: 1953.67})
    monkeypatch.setattr(runner.sync, "centre_bounce_times", lambda con, match_id: {1: [0.0, 315.0], 2: [12.4]})

    windows = runner.centre_bounce_windows(None, 166431312, before_s=2, after_s=8)

    assert windows == [
        {"label": "CB 1 Q1 0:00", "start_s": 44.43, "end_s": 54.43},
        {"label": "CB 2 Q1 5:15", "start_s": 359.43, "end_s": 369.43},
        {"label": "CB 3 Q2 0:12", "start_s": 1964.07, "end_s": 1974.07},
    ]


def test_clip_draws_the_models_keypoints_and_the_fit_frame_by_frame(synced_match):
    pytest.importorskip("cv2")
    from footylab import videos
    from footylab.ground.clip import render_clip
    from footylab.keypoints.schema import ground_lines
    from footylab.media import probe

    con, tmp_path = synced_match
    camera = np.diag([1 / 6, 1 / 6, 1]) @ BEHIND_LEFT

    def fake_model(image):
        pixels, _ = project(camera, GROUND)
        points = np.c_[pixels, np.full(len(GROUND), 0.9)]
        points[0, :2] += 60  # one keypoint the fit should vote out
        return points

    result = render_clip(videos.match_videos(con, 900001)["side"], "side", 1.0, 3.0, fake_model, NAMES, GROUND,
                         ground_lines(160.0, 141.0), tmp_path / "clip.mp4", fps=5, label="CB 1", zero_s=2.0)

    info = probe(tmp_path / "clip.mp4")
    assert (result["frames"], result["fit"]) == (10, 10) and (info.width, info.height) == (320, 180)


def test_ground_timeline_interpolates_between_stored_moments_and_stops_at_long_gaps():
    from footylab.ground.track import GroundTimeline

    times = [0.0, 0.5, 1.0, 5.0]
    timeline = GroundTimeline(times, [panned(0), panned(20), None, panned(100)], WIDTH, HEIGHT)

    halfway = timeline.at(0.25)
    corner = project(halfway, [[-25.0, 25.0]])[0][0]
    assert np.allclose(corner, project(panned(10), [[-25.0, 25.0]])[0][0], atol=1.0)  # half the pan
    assert timeline.at(0.6) is not None and timeline.at(0.9) is None  # 0.5 -> 5.0 is too long a gap to bridge
    assert timeline.at(5.1) is not None and timeline.at(-1.0) is None
