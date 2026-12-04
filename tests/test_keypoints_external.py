"""Importing ground keypoints labelled elsewhere (Roboflow COCO exports) into our schema."""

from __future__ import annotations

import json

import numpy as np
import pytest

from footylab.keypoints import external
from footylab.keypoints.dataset import NOT_LABELLED, export_dataset, frame_keypoints
from footylab.keypoints.geometry import project
from footylab.keypoints.schema import fit_only_points, ground_keypoints

# A camera behind the L goal, roughly as at the MCG: ground metres -> 1920x1080 pixels (as in test_keypoints).
BEHIND_LEFT = np.array([[6.164, -16.81, 772.6], [0.0684, -0.0935, 586.95], [0.00777, -0.00083, 1.0]])
WIDTH, HEIGHT = 1920, 1080
MCG = (160.0, 141.0)
OFFSETS = {1: 46.43, 2: 1953.67, 3: 4145.38, 4: 6275.99}
# Centre square and the near goal: enough clicks, with spares, to check a fit.
VIEW = ["centre_square_far_R", "centre_square_near_R", "centre_square_near_L", "centre_square_far_L",
        "L_goal_post_near", "L_goal_post_far", "L_square_near", "L_square_far"]
GOAL_AREA = ["L_behind_post_near", "L_goal_post_near", "L_goal_post_far", "L_behind_post_far", "L_square_near", "L_square_far"]


def clicks(names, length=MCG[0], width=MCG[1], homography=BEHIND_LEFT):
    """Where the camera sees these marks, as a labeller would click them."""
    marks = {point.name: (point.x, point.y) for point in ground_keypoints(length, width)} | fit_only_points()
    pixels, _ = project(homography, [marks[name] for name in names])
    return {name: [round(float(x), 2), round(float(y), 2)] for name, (x, y) in zip(names, pixels)}


def page_label(placed, frame="f"):
    return {"frame": frame, "status": "done", "placed": placed, "fit_only": {}, "hidden": [], "note": ""}


def test_every_name_they_used_maps_to_one_distinct_mark_of_ours():
    ours = {point.name for point in ground_keypoints(*MCG)} | set(fit_only_points())
    for name_map in external.SCHEMES.values():
        assert set(name_map.values()) <= ours
        assert len(set(name_map.values())) == len(name_map)


def test_old_template_names_are_absolute_as_seen_from_behind_the_L_goal():
    names = external.OLD_TEMPLATE_NAMES
    assert names["goal-post-left-near"] == "L_goal_post_far"       # near end = L, left = far wing
    assert names["point-post-right-far"] == "R_behind_post_near"
    assert names["ctr-square-right-far"] == "centre_square_near_R"
    assert names["ctr-circle-centroid"] == "centre_bounce_spot"     # a fit-only mark
    assert "50m-field-left-near" not in names                       # clicked at no fixed spot


def test_coco_annotation_becomes_a_page_label_scaled_with_covered_and_fit_only_clicks():
    annotation = {"keypoints": [100, 200, 2, 10, 20, 1, 50, 60, 2, 0, 0, 0]}
    theirs = ["ctr-square-left-near", "goal-post-left-near", "ctr-circle-centroid", "50m-top-near"]

    label = external.label_from_coco(annotation, theirs, external.OLD_TEMPLATE_NAMES, "f", scale=(3.0, 1.6875))

    assert label["placed"] == {"centre_square_far_L": [300.0, 337.5], "L_goal_post_far": [30.0, 33.75]}
    assert label["hidden"] == ["L_goal_post_far"]
    assert label["fit_only"] == {"centre_bounce_spot": [150.0, 101.25]}


def test_a_label_with_its_wings_the_wrong_way_round_is_swapped_back():
    truth = clicks(VIEW)
    wrong = page_label({external.swap_wings(name): xy for name, xy in truth.items()})

    oriented = external.orient_label(wrong, WIDTH, HEIGHT, MCG, boundary_known=True, angle="behind_left")

    assert oriented["placed"] == truth
    assert oriented["note"] == "wings swapped on import"


def test_which_end_is_which_comes_from_the_camera_side():
    truth = clicks(VIEW)
    from_the_other_end = page_label({external.turn_half_round(name): xy for name, xy in truth.items()})

    turned = external.orient_label(from_the_other_end, WIDTH, HEIGHT, MCG, boundary_known=True, angle="behind_left")
    kept = external.orient_label(page_label(truth), WIDTH, HEIGHT, MCG, boundary_known=True, angle="behind_left")
    as_if_behind_right = external.orient_label(page_label(truth), WIDTH, HEIGHT, MCG, boundary_known=True,
                                               angle="behind_right")

    assert turned["placed"] == truth and "turned half round" in turned["note"]
    assert kept["placed"] == truth and kept["note"] == ""
    assert "R_goal_post_near" in as_if_behind_right["placed"]  # the near goal must be the camera's own


def test_one_ground_length_is_fitted_per_video_from_all_its_frames():
    shifted = np.array([[1, 0, 40], [0, 1, -25], [0, 0, 1]]) @ BEHIND_LEFT  # the camera pans a little
    frames = [(page_label(clicks(VIEW, 165.0, 140.0, homography)), WIDTH, HEIGHT) for homography in (BEHIND_LEFT, shifted)]

    fit = external.fit_video_length(frames)

    assert fit["length_m"] == pytest.approx(165.0, abs=0.5)
    assert fit["plausible_m"][0] <= 165.0 <= fit["plausible_m"][1] and fit["frames_fitted"] == 2


def _coco_export(folder, images):
    """A one-split Roboflow export using the old template's behind_goal_left class: images is a list of
    (file name, our names to click)."""
    theirs = {ours: name for name, ours in external.OLD_TEMPLATE_NAMES.items()}
    keypoint_names = sorted(theirs.values())
    split = folder / "train"
    split.mkdir(parents=True)
    coco = {"images": [], "annotations": [], "categories": [
        {"id": 0, "name": "field"}, {"id": 1, "name": "behind_goal_left", "keypoints": keypoint_names}]}
    for image_id, (file_name, names) in enumerate(images):
        (split / file_name).write_bytes(b"jpeg")
        positions = {theirs[name]: xy for name, xy in clicks(names).items()}
        triplets = [value for name in keypoint_names
                    for value in ([*positions[name], 2] if name in positions else [0, 0, 0])]
        coco["images"].append({"id": image_id, "file_name": file_name, "width": WIDTH, "height": HEIGHT})
        coco["annotations"].append({"id": image_id, "image_id": image_id, "category_id": 1, "keypoints": triplets})
    (split / "_annotations.coco.json").write_text(json.dumps(coco))


def test_import_keeps_our_matchs_quarter_fits_other_videos_and_holds_back_thin_frames(tmp_path):
    _coco_export(tmp_path / "export", [
        ("angle3_n001_t07000-50_f0175012_jpg.rf.abc.jpg", VIEW),          # our match, quarter 4
        ("Stream0009_Segment_00000_00001_png.rf.def.jpg", VIEW),          # someone else's video
        ("Stream0009_Segment_00000_00002_png.rf.ghi.jpg", VIEW[:3]),      # too few clicks to check
        ("Stream0009_Segment_00000_00003_png.rf.jkl.jpg", GOAL_AREA),    # enough clicks, all in one goal area
    ])

    summary = external.import_coco(tmp_path / "export", "sport-keypoints", tmp_path / "out", source="sp",
                                   venue=MCG, offsets=OFFSETS)

    frames = {frame["id"]: frame for frame in json.loads((tmp_path / "out" / "frames.json").read_text())["frames"]}
    ours, theirs = frames["sp-behind_left-07000.50"], frames["sp-Stream0009_Segment_00000_00001_png"]
    assert (ours["angle"], ours["period"], ours["video_s"]) == ("behind_left", 4, 7000.5)
    assert theirs["angle"] == "behind_left" and theirs["period"] is None and not theirs["boundary_known"]
    assert theirs["length_m"] == pytest.approx(160.0, abs=1.0)
    assert [(item["frame"], item["why"]) for item in summary["held_back"]] == [
        ("sp-Stream0009_Segment_00000_00002_png", "too few clicks to check the fit"),
        ("sp-Stream0009_Segment_00000_00003_png", "clicks cover too little ground (one goal area): the rest would be guessed")]
    assert (tmp_path / "out" / ours["file"]).exists()


def test_export_adds_imported_folders_drops_repeated_moments_and_leaves_unknown_boundaries_out(tmp_path):
    ours_dir, extra_dir = tmp_path / "ours", tmp_path / "extra"
    ours_dir.mkdir()
    extra_dir.mkdir()
    (ours_dir / "a.jpg").write_bytes(b"jpeg")
    (ours_dir / "frames.json").write_text(json.dumps({"length_m": 160, "width_m": 141, "frames": [
        {"id": "a", "file": "a.jpg", "angle": "behind_left", "video_s": 100.0, "period": 1, "width": WIDTH, "height": HEIGHT}]}))
    (ours_dir / "labels.json").write_text(json.dumps({"labels": [page_label(clicks(VIEW), "a")]}))
    for name in ("b.jpg", "c.jpg"):
        (extra_dir / name).write_bytes(b"jpeg")
    (extra_dir / "frames.json").write_text(json.dumps({"length_m": 160, "width_m": 141, "frames": [
        {"id": "b", "file": "b.jpg", "angle": "behind_left", "video_s": 100.2, "period": 1, "width": WIDTH, "height": HEIGHT},
        {"id": "c", "file": "c.jpg", "angle": "behind_left", "video_s": None, "period": None, "width": WIDTH,
         "height": HEIGHT, "length_m": 165.0, "width_m": 140.25, "boundary_known": False}]}))
    (extra_dir / "labels.json").write_text(json.dumps({"labels": [
        page_label(clicks(VIEW), "b"), page_label(clicks(VIEW, 165.0, 140.25), "c")]}))

    summary = export_dataset(ours_dir, ours_dir / "labels.json", tmp_path / "dataset", extra_dirs=(extra_dir,))

    train = json.loads((tmp_path / "dataset" / "train" / "_annotations.coco.json").read_text())
    assert [image["file_name"] for image in train["images"]] == ["a.jpg", "c.jpg"]  # b shows the same moment as a
    assert summary["labels"]["duplicate"] == 1
    names = train["categories"][1]["keypoints"]
    imported = np.array(train["annotations"][1]["keypoints"]).reshape(-1, 3)
    known = np.array(frame_keypoints(page_label(clicks(VIEW, 165.0, 140.25)), WIDTH, HEIGHT, 165.0, 140.25)["keypoints"]).reshape(-1, 3)
    for index, name in enumerate(names):
        if "arc_boundary" in name:
            assert imported[index, 2] == NOT_LABELLED  # never projected where the width is a guess
    assert known[names.index("R_arc_boundary_far"), 2] > 0  # ...though in view
