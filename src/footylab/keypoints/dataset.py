"""Turn labels from the keypoint labelling page into a COCO keypoint dataset for RF-DETR.

A label stores only what the labeller did on one frame:
    {"frame": "behind_left-01234.50", "status": "done" | "skipped" | "in_progress",
     "placed": {"L_goal_post_near": [x_px, y_px], ...},   # points they clicked or dragged
     "hidden": ["centre_square_far_L", ...],              # in the frame but covered (players, graphics)
     "note": "..."}
Keypoint positions are worked out here, not stored. A placed intersection or boundary point stays
where the labeller put it. A placed on_line point keeps only its offset across its line: the fit
slides it along the line to its defined spot (see geometry.fit_to_markings). Every other keypoint
is projected through the fitted homography. So a schema change needs a re-export, not a relabel.

The output mirrors Roboflow's COCO keypoint export (train/valid/test folders, each with
`_annotations.coco.json`; category 0 is the supercategory and category 1 carries the keypoints),
which `rfdetr` trains on directly and Roboflow accepts as an upload.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from footylab.keypoints.geometry import MIN_POINTS, fit_to_markings, is_mirrored, project, reprojection_errors
from footylab.keypoints.schema import fit_only_points, ground_keypoints, turn_half_round

STATUSES = ("done", "skipped", "in_progress")
# How far placed points may sit from the fitted template (RMS, full-resolution pixels). Lens bend
# alone gives about 3 px on the wide behind-goal views.
REVIEW_RMS_PX = 4.0     # exported, but listed to check
HOLD_BACK_RMS_PX = 10.0  # left out of the dataset until fixed: some click is on the wrong spot
NOT_LABELLED, COVERED, VISIBLE = 0, 1, 2  # COCO visibility flags
SAME_MOMENT_S = 0.5  # frames of one angle this close in video time are the same picture
# A picture from behind one goal looks like one from behind the other, so the model can't tell which
# end it faces. We always know the camera, so these views are exported named as if seen from behind
# the L goal (the ground turned half round), and their predictions are turned back with
# schema.turn_half_round.
NAMED_FROM_BEHIND_L_GOAL = ("behind_right",)


class MirroredLabelError(ValueError):
    """The clicks only fit a mirror image of the ground: near and far (or the two ends) are swapped."""


def load_labels(path: Path) -> dict[str, dict]:
    """Labels keyed by frame id, from the page's download ({"labels": [...]}), a plain JSON list, or
    a folder of one JSON document per frame (the page's store read back with ArtifactData)."""
    path = Path(path)
    if path.is_dir():
        documents = [json.loads(file.read_text()) for file in sorted(path.glob("*.json"))]
    else:
        raw = json.loads(path.read_text())
        documents = raw["labels"] if isinstance(raw, dict) else raw
    labels = {}
    for document in documents:
        if document.get("status") not in STATUSES:
            raise ValueError(f"Label for {document.get('frame')!r} has status {document.get('status')!r}; "
                             f"expected one of {STATUSES}.")
        labels[document["frame"]] = document
    return labels


def frame_keypoints(label: dict, width: int, height: int, length_m: float, width_m: float,
                    boundary_known: bool = True) -> dict:
    """COCO keypoint triplets for one labelled frame, with the fit behind them.

    Returns {"keypoints": [x, y, v, ...], "visible": n, "fit_points": n, "rms_px": float | None,
    "homography": 3x3 list | None}. Without four fit points there is no homography and only the
    placed points are labelled. A label may also carry "fit_only" clicks (imported labels: marks
    from schema.fit_only_points), which count as intersections in the fit but are never exported.
    With boundary_known=False (a ground whose width we don't know), boundary points are labelled
    only where the labeller placed them, never projected.
    Raises MirroredLabelError for a mirrored fit and ValueError for unknown keypoint names.
    """
    schema = ground_keypoints(length_m, width_m)
    placed = {name: np.asarray(xy, dtype=float) for name, xy in label.get("placed", {}).items()}
    fit_only = label.get("fit_only", {})
    extra_marks = fit_only_points()
    unknown = sorted(set(placed) - {point.name for point in schema}) + sorted(set(fit_only) - set(extra_marks))
    if unknown:
        raise ValueError(f"Label for {label['frame']!r} places unknown keypoints {unknown}.")
    hidden = set(label.get("hidden", []))

    corners = [point for point in schema if point.name in placed and point.kind == "intersection"]
    on_lines = [point for point in schema if point.name in placed and point.kind == "on_line"]
    homography, rms = None, None
    fit_corners = len(corners) + len(fit_only)
    if 2 * fit_corners + len(on_lines) >= 2 * MIN_POINTS and fit_corners + len(on_lines) >= MIN_POINTS:
        corner_ground = np.array([[p.x, p.y] for p in corners] + [extra_marks[name] for name in fit_only]).reshape(-1, 2)
        corner_image = np.array([placed[p.name] for p in corners] + list(fit_only.values()), dtype=float).reshape(-1, 2)
        line_ground = np.array([[p.x, p.y] for p in on_lines]).reshape(-1, 2)
        homography, slid = fit_to_markings(
            corner_ground, corner_image, line_ground, np.array([p.along for p in on_lines]).reshape(-1, 2),
            np.array([placed[p.name] for p in on_lines]).reshape(-1, 2),
        )
        fit_ground = np.r_[corner_ground, line_ground]
        if is_mirrored(homography, fit_ground):
            raise MirroredLabelError(f"Label for {label['frame']!r} is mirrored: near and far (or the ends) are swapped.")
        errors = reprojection_errors(homography, fit_ground, np.r_[corner_image, slid])
        rms = float(np.sqrt(np.mean(errors ** 2)))
        placed.update({point.name: position for point, position in zip(on_lines, slid)})

    triplets, visible = [], 0
    for point in schema:
        position = placed.get(point.name)
        projectable = boundary_known or point.kind != "boundary"
        if position is None and homography is not None and projectable:
            pixels, in_front = project(homography, [[point.x, point.y]])
            position = pixels[0] if in_front[0] else None
        inside = position is not None and 0 <= position[0] < width and 0 <= position[1] < height
        if not inside:
            triplets.extend([0.0, 0.0, NOT_LABELLED])
            continue
        flag = COVERED if point.name in hidden else VISIBLE
        visible += flag == VISIBLE
        triplets.extend([round(float(position[0]), 2), round(float(position[1]), 2), flag])
    return {
        "keypoints": triplets, "visible": visible, "fit_points": fit_corners + len(on_lines),
        "rms_px": None if rms is None else round(rms, 2),
        "homography": None if homography is None else homography.round(8).tolist(),
    }


def _bounding_box(triplets: list[float]) -> list[float]:
    labelled = [(x, y) for x, y, flag in zip(triplets[0::3], triplets[1::3], triplets[2::3]) if flag != NOT_LABELLED]
    xs, ys = [x for x, _ in labelled], [y for _, y in labelled]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def _empty_split() -> dict:
    return {"info": {"description": "AFL ground keypoints (footylab)"}, "images": [], "annotations": [],
            "categories": []}


def _sources(frames_dir: Path, labels_path: Path, extra_dirs: tuple[Path, ...]) -> list[tuple[Path, dict, dict]]:
    """(frames folder, manifest, labels by frame id) for our labelled frames, then each imported folder
    (`footylab keypoints import` writes frames.json and labels.json side by side)."""
    sources = [(Path(frames_dir), json.loads((Path(frames_dir) / "frames.json").read_text()), load_labels(labels_path))]
    for folder in map(Path, extra_dirs):
        sources.append((folder, json.loads((folder / "frames.json").read_text()), load_labels(folder / "labels.json")))
    return sources


def _seen_before(frame: dict, kept_moments: dict[str, list[float]]) -> bool:
    """Is this the same picture as a frame already exported (same angle, same moment of the match)?"""
    if frame.get("video_s") is None:
        return False
    return any(abs(frame["video_s"] - moment) < SAME_MOMENT_S for moment in kept_moments.get(frame["angle"], []))


def _annotation(frame: dict, label: dict, manifest: dict, review: list) -> dict | None:
    """The COCO annotation for a frame marked done, or None (noted in review) if it must be held back."""
    try:
        result = frame_keypoints(label, frame["width"], frame["height"], frame.get("length_m", manifest["length_m"]),
                                 frame.get("width_m", manifest["width_m"]), boundary_known=frame.get("boundary_known", True))
    except ValueError as error:  # mirrored or degenerate: leave the frame out until it's fixed
        review.append({"frame": frame["id"], "rms_px": None, "why": str(error)})
        return None
    if result["visible"] == 0:
        review.append({"frame": frame["id"], "rms_px": result["rms_px"], "why": "marked done but no keypoint in frame"})
        return None
    rms = result["rms_px"]
    if rms is not None and rms > HOLD_BACK_RMS_PX:
        review.append({"frame": frame["id"], "rms_px": rms, "why": "held back: a click is off its marking"})
        return None
    if rms is not None and rms > REVIEW_RMS_PX:
        review.append({"frame": frame["id"], "rms_px": rms, "why": "exported; placed points sit a little off the template"})
    keypoints = result["keypoints"]
    if frame["angle"] in NAMED_FROM_BEHIND_L_GOAL:
        keypoints = turned_half_round(keypoints, frame.get("length_m", manifest["length_m"]),
                                      frame.get("width_m", manifest["width_m"]))
    box = _bounding_box(keypoints)
    return {
        "category_id": 1, "bbox": box, "area": box[2] * box[3], "iscrowd": 0, "keypoints": keypoints,
        "num_keypoints": sum(1 for flag in keypoints[2::3] if flag != NOT_LABELLED),
    }


def turned_half_round(triplets: list[float], length_m: float, width_m: float) -> list[float]:
    """COCO keypoint triplets renamed by the ground's half-turn symmetry: the triplet labelled
    L_goal_post_near goes to R_goal_post_far, and so on. Applying it twice gives the original."""
    names = [point.name for point in ground_keypoints(length_m, width_m)]
    by_name = {name: triplets[3 * index: 3 * index + 3] for index, name in enumerate(names)}
    return [value for name in names for value in by_name[turn_half_round(name)]]


def export_dataset(frames_dir: Path, labels_path: Path, out_dir: Path, valid_periods: tuple[int, ...] = (4,),
                   extra_dirs: tuple[Path, ...] = ()) -> dict:
    """Write train/valid/test COCO folders from the labelled frames; return a summary.

    Frames from `valid_periods` go to valid (and test, a copy of valid until a second match is
    labelled), the rest to train, so neighbouring moments never sit on both sides. Frames with no
    period (other matches, imported from elsewhere) go to train. Skipped frames (no ground in view,
    e.g. a crowd shot) are kept as images with no annotation.

    `extra_dirs` are folders written by `footylab keypoints import`. A frame showing the same moment of
    the same angle as one already taken is dropped, so our own label wins. A frame may carry its own
    venue size (length_m, width_m, boundary_known); otherwise its manifest's applies.
    """
    sources = _sources(frames_dir, labels_path, extra_dirs)
    names = [point.name for point in ground_keypoints(sources[0][1]["length_m"], sources[0][1]["width_m"])]
    categories = [
        {"id": 0, "name": "ground-markings", "supercategory": "none"},
        {"id": 1, "name": "ground", "supercategory": "ground-markings", "keypoints": names, "skeleton": []},
    ]
    splits = {"train": _empty_split(), "valid": _empty_split()}
    image_sources: dict[tuple[str, str], Path] = {}  # (split, file name) -> folder the image comes from
    review, counts = [], {status: 0 for status in (*STATUSES, "unlabelled", "duplicate")}
    kept_moments: dict[str, list[float]] = {}

    for source_dir, manifest, labels in sources:
        for frame in manifest["frames"]:
            label = labels.get(frame["id"])
            status = label["status"] if label else "unlabelled"
            if status in ("done", "skipped") and _seen_before(frame, kept_moments):
                status = "duplicate"
            counts[status] += 1
            if status not in ("done", "skipped"):
                continue
            annotation = _annotation(frame, label, manifest, review) if status == "done" else None
            if status == "done" and annotation is None:
                continue

            # Skipped frames (no ground in view) stay in as images without an annotation.
            split_name = "valid" if frame.get("period") in valid_periods else "train"
            split = splits[split_name]
            image_id = len(split["images"])
            split["images"].append({"id": image_id, "file_name": frame["file"], "width": frame["width"],
                                    "height": frame["height"],
                                    "extra": {"angle": frame["angle"], "video_s": frame.get("video_s"),
                                              "source": frame.get("source", "footylab")}})
            image_sources[(split_name, frame["file"])] = source_dir
            if annotation:
                split["annotations"].append({"id": len(split["annotations"]), "image_id": image_id, **annotation})
            if frame.get("video_s") is not None:
                kept_moments.setdefault(frame["angle"], []).append(frame["video_s"])

    out_dir = Path(out_dir)
    for split_name, coco in (("train", splits["train"]), ("valid", splits["valid"]), ("test", splits["valid"])):
        folder = out_dir / split_name
        folder.mkdir(parents=True, exist_ok=True)
        source_split = "train" if split_name == "train" else "valid"
        for image in coco["images"]:
            shutil.copy2(image_sources[(source_split, image["file_name"])] / image["file_name"], folder / image["file_name"])
        (folder / "_annotations.coco.json").write_text(json.dumps({**coco, "categories": categories}))

    return {
        "out_dir": str(out_dir), "keypoints": len(names), "labels": counts,
        "train": {"images": len(splits["train"]["images"]), "annotated": len(splits["train"]["annotations"])},
        "valid": {"images": len(splits["valid"]["images"]), "annotated": len(splits["valid"]["annotations"]),
                  "periods": list(valid_periods)},
        "test": "same frames as valid (one match labelled so far)",
        "to_review": review,
    }
