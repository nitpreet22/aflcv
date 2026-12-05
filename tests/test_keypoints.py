"""Ground keypoints: the schema's geometry, the homography fit, frame sampling and the COCO export."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest

from footylab.keypoints.dataset import COVERED, NOT_LABELLED, export_dataset, frame_keypoints, load_labels
from footylab.keypoints.frames import extract_frames, stratified_times
from footylab.keypoints.geometry import fit_homography, is_mirrored, project
from footylab.keypoints.schema import ground_keypoints, schema_document, turn_half_round

MCG = (160.0, 141.0)
# A camera behind the L goal, roughly as at the MCG: ground metres -> 1920x1080 pixels.
BEHIND_LEFT = np.array([[6.164, -16.81, 772.6], [0.0684, -0.0935, 586.95], [0.00777, -0.00083, 1.0]])


def by_name(length=MCG[0], width=MCG[1]):
    return {point.name: point for point in ground_keypoints(length, width)}


def image_direction_along(name, homography=BEHIND_LEFT):
    """Unit vector, in pixels, along the painted line through an on_line keypoint."""
    point = by_name()[name]
    (here, ahead), _ = project(homography, [[point.x, point.y], [point.x + point.along[0], point.y + point.along[1]]])
    return (ahead - here) / np.linalg.norm(ahead - here)


def pixels_of(names, homography=BEHIND_LEFT):
    points = by_name()
    pixels, _ = project(homography, [[points[n].x, points[n].y] for n in names])
    return {name: [round(float(x), 2), round(float(y), 2)] for name, (x, y) in zip(names, pixels)}


def test_schema_has_40_uniquely_named_points_and_no_left_right_words_for_rfdetr_flip_pairs():
    names = [point.name for point in ground_keypoints(*MCG)]

    assert len(names) == len(set(names)) == 40
    assert not any(token in {"left", "right"} for name in names for token in name.lower().split("_"))


def test_markings_sit_where_the_laws_put_them():
    points = by_name()

    assert (points["R_goal_post_far"].x, points["R_goal_post_far"].y) == (80.0, 3.2)
    assert points["R_behind_post_near"].y == pytest.approx(-9.6)
    assert points["L_square_near"].x == pytest.approx(-71.0)  # 9 m out from the goal line
    for name in ("L_arc_middle", "L_arc_near_25", "L_arc_far_50", "L_arc_boundary_near"):
        assert math.hypot(points[name].x + 80, points[name].y) == pytest.approx(50.0)  # from the goal line's centre
    meets = points["R_arc_boundary_far"]
    assert (meets.x / 80) ** 2 + (meets.y / 70.5) ** 2 == pytest.approx(1.0, abs=1e-6)  # on the boundary ellipse


def test_the_two_ends_mirror_each_other_through_the_centre():
    points = by_name()
    for name, point in points.items():
        if name.startswith("L_"):
            twin = points["R_" + name[2:]]
            assert (twin.x, twin.y) == pytest.approx((-point.x, point.y))


def test_venue_dimensions_outside_the_laws_are_refused():
    with pytest.raises(ValueError, match="outside the laws"):
        ground_keypoints(120, 100)


def test_schema_document_lists_keypoints_and_drawable_lines():
    document = schema_document(*MCG, venue="MCG")

    assert [point["name"] for point in document["keypoints"]][:2] == ["centre_square_near_L", "centre_square_near_R"]
    assert {line["name"] for line in document["lines"]} >= {"centre_square", "L_arc", "R_goal_square", "boundary_far"}
    assert not next(line for line in document["lines"] if line["name"] == "boundary_near")["painted"]


def test_fit_recovers_the_camera_from_four_corners_and_projects_the_rest():
    corners = ["centre_square_far_R", "centre_square_near_R", "centre_square_near_L", "centre_square_far_L"]
    points = by_name()
    placed = pixels_of(corners)

    fitted = fit_homography([[points[n].x, points[n].y] for n in corners], [placed[n] for n in corners])

    expected = pixels_of(["R_square_far"])["R_square_far"]
    projected, in_front = project(fitted, [[points["R_square_far"].x, points["R_square_far"].y]])
    assert projected[0] == pytest.approx(expected, abs=0.02) and in_front[0]


def test_points_along_one_line_cannot_fix_a_camera():
    with pytest.raises(ValueError, match="degenerate"):
        fit_homography([[0, 0], [10, 0], [20, 0], [30, 0]], [[0, 0], [10, 0], [20, 0], [30, 0]])


def test_swapping_near_and_far_is_caught_as_mirrored():
    ground = np.array([[25, 25], [25, -25], [-25, -25], [-25, 25]], dtype=float)
    image, _ = project(BEHIND_LEFT, ground)

    assert not is_mirrored(fit_homography(ground, image), ground)
    assert is_mirrored(fit_homography(ground * [1, -1], image), ground * [1, -1])


def test_frames_are_spread_one_per_equal_slice_of_playing_time():
    windows = [(1, 100.0, 1900.0), (2, 2500.0, 4300.0)]  # two 30-minute quarters with a break between

    picks = stratified_times(windows, 4, random.Random(0))

    assert [period for period, _ in picks] == [1, 1, 2, 2]
    assert all(0 <= seconds <= 1800 for _, seconds in picks)
    assert picks[0][1] < 900 <= picks[1][1]


def test_label_keeps_corners_slides_line_points_along_their_line_and_flags_covered_and_off_frame():
    corners = ["centre_square_far_R", "centre_square_near_R", "centre_square_near_L", "centre_square_far_L"]
    placed = pixels_of(corners)
    true_arc = np.array(pixels_of(["L_arc_middle"])["L_arc_middle"])
    along = image_direction_along("L_arc_middle")
    across = np.array([-along[1], along[0]])
    # Clicked 30 px along the painted arc from the defined spot and 2 px across it.
    placed["L_arc_middle"] = (true_arc + 30 * along + 2 * across).tolist()
    label = {"frame": "f", "status": "done", "placed": placed, "hidden": ["centre_circle_L"]}

    result = frame_keypoints(label, 1920, 1080, *MCG)

    names = [point.name for point in ground_keypoints(*MCG)]
    triplet = {name: result["keypoints"][3 * i:3 * i + 3] for i, name in enumerate(names)}
    labelled = np.array(triplet["L_arc_middle"][:2])
    assert (labelled - true_arc) @ along == pytest.approx(0, abs=0.5)  # slid back along the arc
    assert (labelled - true_arc) @ across == pytest.approx(2, abs=0.6)  # its offset across the arc is kept
    assert triplet["centre_square_far_R"][:2] == placed["centre_square_far_R"]  # corners stay as clicked
    assert triplet["R_square_far"][:2] == pytest.approx(pixels_of(["R_square_far"])["R_square_far"], abs=1.0)
    assert triplet["centre_circle_L"][2] == COVERED
    assert triplet["L_goal_post_near"] == [0.0, 0.0, NOT_LABELLED]  # below the frame's bottom edge
    assert result["fit_points"] == 5 and result["rms_px"] < 1.5


def test_a_click_far_along_a_line_no_longer_drags_the_fit_off():
    corners = ["centre_square_far_R", "centre_square_near_R", "centre_square_near_L", "centre_square_far_L",
               "centre_circle_near", "centre_circle_far"]
    placed = pixels_of(corners)
    arc = np.array(pixels_of(["L_arc_near_25"])["L_arc_near_25"])
    placed["L_arc_near_25"] = (arc + 40 * image_direction_along("L_arc_near_25")).tolist()  # on the arc, off 25 degrees

    result = frame_keypoints({"frame": "f", "status": "done", "placed": placed}, 1920, 1080, *MCG)

    assert result["rms_px"] < 1


def test_export_writes_roboflow_style_folders_and_holds_back_bad_labels(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = []
    for i, (period, status) in enumerate([(1, "done"), (1, "skipped"), (4, "done"), (2, "done"), (3, "in_progress")]):
        (frames_dir / f"f{i}.jpg").write_bytes(b"jpeg")
        frames.append({"id": f"f{i}", "file": f"f{i}.jpg", "angle": "behind_left", "video_s": i * 100.0,
                       "period": period, "period_secs": 10.0, "width": 1920, "height": 1080})
    (frames_dir / "frames.json").write_text(json.dumps({"match_id": 1, "venue": "MCG", "length_m": 160,
                                                       "width_m": 141, "frames": frames}))
    corners = ["centre_square_far_R", "centre_square_near_R", "centre_square_near_L", "centre_square_far_L"]
    good = pixels_of(corners)
    mirrored = dict(zip(["centre_square_near_R", "centre_square_far_R", "centre_square_far_L", "centre_square_near_L"],
                        good.values()))
    labels = [
        {"frame": "f0", "status": "done", "placed": good},
        {"frame": "f1", "status": "skipped", "placed": {}},
        {"frame": "f2", "status": "done", "placed": good},
        {"frame": "f3", "status": "done", "placed": mirrored},
        {"frame": "f4", "status": "in_progress", "placed": {}},
    ]
    (tmp_path / "labels.json").write_text(json.dumps({"labels": labels}))

    summary = export_dataset(frames_dir, tmp_path / "labels.json", tmp_path / "dataset", valid_periods=(4,))

    train = json.loads((tmp_path / "dataset" / "train" / "_annotations.coco.json").read_text())
    assert [image["file_name"] for image in train["images"]] == ["f0.jpg", "f1.jpg"]  # f3 held back, f4 unfinished
    assert len(train["annotations"]) == 1 and len(train["categories"][1]["keypoints"]) == 40
    assert summary["valid"]["annotated"] == 1 and (tmp_path / "dataset" / "test" / "f2.jpg").exists()
    assert [item["frame"] for item in summary["to_review"]] == ["f3"]
    assert "mirrored" in summary["to_review"][0]["why"]


def test_frames_command_extracts_jpegs_with_a_manifest_and_schema(synced_match):
    con, tmp_path = synced_match
    con.execute("UPDATE events SET venue_name = 'MCG'")

    summary = extract_frames(con, 900001, per_angle=2, out_dir=tmp_path / "frames", angles=["side"])

    manifest = json.loads((tmp_path / "frames" / "frames.json").read_text())
    assert summary["frames"] == 2 and manifest["length_m"] == 160
    assert all((tmp_path / "frames" / frame["file"]).stat().st_size > 0 for frame in manifest["frames"])
    assert len(json.loads((tmp_path / "frames" / "schema.json").read_text())["keypoints"]) == 40


def test_labels_load_from_a_download_or_a_folder_of_per_frame_documents(tmp_path):
    label = {"frame": "f0", "status": "done", "placed": {}}
    (tmp_path / "download.json").write_text(json.dumps({"labels": [label]}))
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "f0.json").write_text(json.dumps(label))

    assert load_labels(tmp_path / "download.json") == load_labels(tmp_path / "store") == {"f0": label}


def test_turning_names_half_round_is_turning_the_ground_180_degrees():
    points = by_name()
    for name, point in points.items():
        twin = points[turn_half_round(name)]
        assert (twin.x, twin.y) == pytest.approx((-point.x, -point.y))
        assert turn_half_round(turn_half_round(name)) == name


def test_behind_right_frames_are_exported_named_as_if_from_behind_the_L_goal(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "r.jpg").write_bytes(b"jpeg")
    (frames_dir / "frames.json").write_text(json.dumps({"length_m": 160, "width_m": 141, "frames": [
        {"id": "r", "file": "r.jpg", "angle": "behind_right", "video_s": 1.0, "period": 1, "width": 1920, "height": 1080}]}))
    corners = ["centre_square_far_R", "centre_square_near_R", "centre_square_near_L", "centre_square_far_L"]
    label = {"frame": "r", "status": "done", "placed": pixels_of(corners)}
    (tmp_path / "labels.json").write_text(json.dumps({"labels": [label]}))

    export_dataset(frames_dir, tmp_path / "labels.json", tmp_path / "dataset")

    coco = json.loads((tmp_path / "dataset" / "train" / "_annotations.coco.json").read_text())
    names = coco["categories"][1]["keypoints"]
    exported = np.array(coco["annotations"][0]["keypoints"]).reshape(-1, 3)
    as_labelled = np.array(frame_keypoints(label, 1920, 1080, *MCG)["keypoints"]).reshape(-1, 3)
    for name in names:
        assert exported[names.index(turn_half_round(name))].tolist() == as_labelled[names.index(name)].tolist()
