"""Import AFL ground keypoints labelled elsewhere (Roboflow COCO exports) as labels in our schema.

Other labellers used other names for the same painted marks. A name map turns each of their
keypoints into one of ours, and their clicks become a label in the page's format ("placed",
"hidden"), so the export fits, slides and checks them exactly like ours (dataset.frame_keypoints).

Two schemes are known:
- "sport-keypoints" (sportscvanalysis, extended in nitpreets-workspace): one template per view.
  Names are absolute, as seen from behind the L goal: "near"/"far" are the L/R ends and
  "left"/"right" the far/near wings.
- "afl-keypoint-detection" (aeyron): numbered points 1-24 on broadcast frames, mapped by where
  each number lands on the ground (fit from the centre square, every other click mapped back).
Marks our 40 keypoints don't include but whose ground position is exact (centre bounce spot, inner
circle on the centre line) help the fit as "fit_only" clicks and are never exported. Wing and
interchange points on the boundary are dropped.

Nobody has looked at an imported frame's fit, so it is held back unless its RMS can mean something:
it needs spare clicks (MIN_FIT_EQUATIONS; a homography needs 8) spread over enough ground
(MIN_CLICK_SPREAD_M2), since a fit from one goal area alone guesses the rest of the ground.

Orientation: a label that only fits mirrored had its wings the other way round, so they are
swapped. The ground looks the same turned half way round, so which end is which comes from the
camera's side (orient_label). Either fix is recorded in the label's note.

Venue size: frames named like our extracted ones (angle2_..._t07876-45_...) are from our match, so
its venue and quarter are known. For other footage, all frames of one video share a ground, so one
length is fitted to all of that video's clicks together (one frame alone rarely pins it down).
Their width is unknown, so boundary points are labelled only where clicked.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from footylab.keypoints.dataset import NOT_LABELLED, MirroredLabelError, frame_keypoints
from footylab.keypoints.frames import frame_id
from footylab.keypoints.schema import fit_only_points, ground_keypoints, swap_wings, turn_half_round
from footylab.media import run_ffmpeg
from footylab.videos import ANGLES

# Their name -> ours: one of our keypoints, or a mark from schema.fit_only_points (fit, never exported).
OLD_TEMPLATE_NAMES = {
    "ctr-square-left-near": "centre_square_far_L", "ctr-square-left-far": "centre_square_far_R",
    "ctr-square-right-far": "centre_square_near_R", "ctr-square-right-near": "centre_square_near_L",
    "ctr-circle-outer-left": "centre_circle_far", "ctr-circle-outer-right": "centre_circle_near",
    "ctr-circle-outer-near": "centre_circle_L", "ctr-circle-outer-far": "centre_circle_R",
    "ctr-circle-centroid": "centre_bounce_spot",
    **{f"{old}-{end_word}": f"{end}_{new}" for end_word, end in (("near", "L"), ("far", "R")) for old, new in (
        ("point-post-left", "behind_post_far"), ("goal-post-left", "goal_post_far"),
        ("goal-post-right", "goal_post_near"), ("point-post-right", "behind_post_near"),
        ("goal-square-left", "square_far"), ("goal-square-right", "square_near"),
        ("50m-top", "arc_middle"),
        ("50m-boundary-left", "arc_boundary_far"), ("50m-boundary-right", "arc_boundary_near"),
    )},
    # Not used: "50m-field-*" was clicked at different places round the arc (30 degrees in some
    # videos, 32-42 in our match's), so it isn't one mark, and too far round to slide along a tangent.
}
AEYRON_NAMES = {
    "1": "L_behind_post_far", "2": "L_goal_post_far", "3": "L_goal_post_near", "4": "L_behind_post_near",
    "5": "L_square_far", "6": "L_square_near", "7": "L_arc_boundary_far",
    "9": "centre_square_far_L", "10": "centre_square_far_R", "11": "centre_circle_far",
    "12": "centre_inner_circle_far", "13": "centre_inner_circle_near", "14": "centre_circle_near",
    "15": "centre_square_near_L", "16": "centre_square_near_R", "17": "R_arc_boundary_far",
    "19": "R_behind_post_far", "20": "R_goal_post_far", "21": "R_goal_post_near", "22": "R_behind_post_near",
    "23": "R_square_far", "24": "R_square_near",
}
SCHEMES = {"sport-keypoints": OLD_TEMPLATE_NAMES, "afl-keypoint-detection": AEYRON_NAMES}
# The old template's classes say which way the camera looks (it named its views from behind the L goal).
VIEW_CLASS_ANGLES = {"behind_goal_left": "behind_left", "side": "side", "side_left": "side", "side_right": "side"}
FIT_ONLY_NAMES = frozenset(fit_only_points())

# Frames we extracted ourselves, as named in the sport-keypoints project: angle2_n120_t07876-45_f0197007
OUR_FRAME_NAME = re.compile(r"^angle(?P<angle>\d)_n\d+_t(?P<seconds>\d+)-(?P<hundredths>\d\d)_f\d+")
MIN_FIT_EQUATIONS = 12  # a homography needs 8; the spare ones let a wrong click show in the fit's RMS
# The clicks must spread over this much ground (their bounding box, square metres). One goal area
# (posts and goal square) covers 173 m2, and a fit from it alone guesses the rest of the ground.
MIN_CLICK_SPREAD_M2 = 400.0
LENGTHS_M = np.arange(135.0, 185.5, 0.5)  # AFL grounds fall in 135-185 m
LENGTH_TOLERANCE = 1.05  # lengths within 5% of the best total squared error count as fitting equally well
# Their videos: "Stream0002_Segment_00001_00001_png" -> "Stream0002_png", "frame_0053_jpg" -> "frame_jpg"
# (Roboflow keeps the original extension in the name; frames saved differently may be another video).
# Frames of one video share a ground, so its length is fitted from all of them together.
VIDEO_OF_FRAME = re.compile(r"^(?P<video>.+?)(?:_Segment.*?|_\d+)(?P<extension>_(?:jpg|jpeg|png))?$")


def placeholder_width(length_m: float) -> float:
    """A width the schema accepts, for grounds whose width we don't know. It only places boundary
    points, which are then left out unless clicked (boundary_known=False)."""
    return float(np.clip(0.85 * length_m, 110.0, 155.0))


def label_from_coco(annotation: dict, keypoint_names: list[str], name_map: dict[str, str], frame: str,
                    scale: tuple[float, float] = (1.0, 1.0)) -> dict:
    """A page-format label from one COCO annotation: their clicks under our names, scaled by `scale`.
    Clicks on marks we don't export go in "fit_only"."""
    triplets = np.asarray(annotation["keypoints"], dtype=float).reshape(-1, 3)
    placed, fit_only, hidden = {}, {}, []
    for theirs, (x, y, flag) in zip(keypoint_names, triplets):
        ours = name_map.get(theirs)
        if ours is None or flag == NOT_LABELLED:
            continue
        position = [round(x * scale[0], 2), round(y * scale[1], 2)]
        if ours in FIT_ONLY_NAMES:
            fit_only[ours] = position
            continue
        placed[ours] = position
        if flag == 1:
            hidden.append(ours)
    return {"frame": frame, "status": "done", "placed": placed, "fit_only": fit_only, "hidden": hidden, "note": ""}


def renamed(label: dict, rename, note: str) -> dict:
    """The label with every keypoint name passed through `rename`, and why in its note."""
    return {**label, "placed": {rename(name): xy for name, xy in label["placed"].items()},
            "fit_only": {rename(name): xy for name, xy in label["fit_only"].items()},
            "hidden": [rename(name) for name in label["hidden"]],
            "note": "; ".join(filter(None, [label["note"], note]))}


def fit_equations(label: dict) -> int:
    """How many equations the label's clicks give the fit: two per exact point, one per line point."""
    kinds = {point.name: point.kind for point in ground_keypoints(160.0, placeholder_width(160.0))}
    exact = sum(kinds[name] == "intersection" for name in label["placed"]) + len(label["fit_only"])
    on_lines = sum(kinds[name] == "on_line" for name in label["placed"])
    return 2 * exact + on_lines


def click_spread_m2(label: dict, length_m: float) -> float:
    """Area of ground (square metres) the box around the label's fit clicks covers."""
    marks = {point.name: (point.x, point.y) for point in ground_keypoints(length_m, placeholder_width(length_m))
             if point.kind != "boundary"}
    ground = np.array([marks[name] for name in label["placed"] if name in marks]
                      + [fit_only_points()[name] for name in label["fit_only"]], dtype=float).reshape(-1, 2)
    if len(ground) < 2:
        return 0.0
    extent = ground.max(axis=0) - ground.min(axis=0)
    return float(extent[0] * extent[1])


def camera_side_ok(label: dict, venue: tuple[float, float], angle: str) -> bool:
    """Do the clicks put the camera on its own side of the ground? Further up the picture is further
    from the camera, so the clicks' ground coordinate away from the camera should rise with their
    height in the picture.

    Our side and broadcast cameras film from the near wing (away = +y); behind_left stands behind
    the L goal (away = +x), behind_right behind the R goal (away = -x). For other footage the
    clicks decide: looking down the ground counts as from behind the L goal (as the old template
    named it), across it as from the near wing.
    """
    marks = {point.name: (point.x, point.y) for point in ground_keypoints(venue[0], venue[1])}
    marks.update(fit_only_points())
    clicks = {**label["placed"], **label["fit_only"]}
    ground = np.array([marks[name] for name in clicks], dtype=float)
    height_in_picture = -np.array([xy[1] for xy in clicks.values()], dtype=float)
    if len(clicks) < 3 or np.ptp(height_in_picture) == 0:
        return True  # too few clicks to say; keep the labeller's naming

    def rises_with_height(values: np.ndarray) -> float:
        return 0.0 if np.ptp(values) == 0 else float(np.corrcoef(height_in_picture, values)[0, 1])

    down_the_ground, across_it = rises_with_height(ground[:, 0]), rises_with_height(ground[:, 1])
    if angle == "behind_left":
        return down_the_ground > 0
    if angle == "behind_right":
        return down_the_ground < 0
    if angle in ("side", "broadcast"):
        return across_it > 0
    return down_the_ground > 0 if abs(down_the_ground) > abs(across_it) else across_it > 0


def orient_label(label: dict, width: int, height: int, venue: tuple[float, float], boundary_known: bool,
                 angle: str) -> dict | None:
    """Name the label's clicks the way our schema means them; None if no naming fits one ground.

    A label that only fits mirrored has its wings the wrong way round, so they are swapped. The
    ground looks the same turned half way round, so a fit alone can't tell which end is which: the
    camera's side decides (camera_side_ok).
    """
    for candidate in (label, renamed(label, swap_wings, "wings swapped on import")):
        try:
            frame_keypoints(candidate, width, height, *venue, boundary_known=boundary_known)
        except MirroredLabelError:
            continue
        except ValueError:  # degenerate clicks: nothing to orient by; the export holds the frame back
            return candidate
        if not camera_side_ok(candidate, venue, angle):
            candidate = renamed(candidate, turn_half_round, "turned half round on import (camera side)")
        return candidate
    return None


def fit_video_length(frames: list[tuple[dict, int, int]]) -> dict:
    """Fit one ground length to all the labelled frames of one video (label, width, height).

    Each length is scored by the sum over frames of their squared fit RMS. Returns {"length_m",
    "plausible_m": [low, high], "frames_fitted"}; length_m is None if no frame has enough clicks to
    fit, or if the best length sits at the edge of the AFL range (the clicks don't fit a real ground).
    """
    totals = np.zeros(len(LENGTHS_M))
    fitted = 0
    for label, width, height in frames:
        try:
            errors = [frame_keypoints(label, width, height, length, placeholder_width(length),
                                      boundary_known=False)["rms_px"] for length in LENGTHS_M]
        except ValueError:  # degenerate, or so near it that some lengths mirror it: no help with the length
            continue
        if errors[0] is None or not np.all(np.isfinite(errors)):  # too few clicks, or all on one line
            continue
        totals += np.square(errors)
        fitted += 1
    if not fitted:
        return {"length_m": None, "plausible_m": None, "frames_fitted": 0}
    best = int(np.argmin(totals))
    plausible = LENGTHS_M[totals <= totals[best] * LENGTH_TOLERANCE]
    at_edge = best in (0, len(LENGTHS_M) - 1)
    return {"length_m": None if at_edge else float(LENGTHS_M[best]),
            "plausible_m": [float(plausible.min()), float(plausible.max())], "frames_fitted": fitted}


def _period(video_s: float, offsets: dict[int, float]) -> int:
    """The quarter a moment of the (break-free) match video falls in; before the first bounce counts as quarter 1."""
    started = [period for period, offset in offsets.items() if offset <= video_s]
    return max(started) if started else min(offsets)


def import_coco(coco_dir: Path, scheme: str, out_dir: Path, source: str, venue: tuple[float, float] | None = None,
                offsets: dict[int, float] | None = None, original_size: tuple[int, int] | None = None,
                angle: str | None = None) -> dict:
    """Convert a Roboflow COCO export (train/valid/test folders) into a folder `footylab keypoints export
    --extra` takes: the images, frames.json and labels.json. Returns a summary.

    venue: (length, width) of our match, for frames named like ours; offsets: its sync offsets per
    quarter, so those frames keep their quarter (and quarter 4 stays out of training). original_size:
    the size the images were taken at, when the export stretched them (e.g. to 640x640). angle: the
    camera view of frames not from our match, when the source doesn't say (e.g. "broadcast").
    """
    name_map = SCHEMES[scheme]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    converted, held_back, unmapped = [], [], set()  # converted: (frame record, label, image file, exported size)
    seen_ids = set()

    # Pass 1: their clicks under our names, named the way our schema means them (orient_label).
    for split_dir in sorted(path for path in Path(coco_dir).iterdir() if (path / "_annotations.coco.json").exists()):
        coco = json.loads((split_dir / "_annotations.coco.json").read_text())
        categories = {category["id"]: category for category in coco["categories"]}
        images = {image["id"]: image for image in coco["images"]}
        for annotation in coco["annotations"]:
            category = categories[annotation["category_id"]]
            keypoint_names = category.get("keypoints") or []
            unmapped.update(name for name in keypoint_names if name not in name_map)
            image = images[annotation["image_id"]]
            frame = _frame_record(image, source, original_size, offsets,
                                  angle=VIEW_CLASS_ANGLES.get(category["name"], angle or "unknown"))
            if frame["id"] in seen_ids:
                held_back.append({"frame": frame["id"], "why": "a second ground annotation on the same image; kept the first"})
                continue
            seen_ids.add(frame["id"])
            label = label_from_coco(annotation, keypoint_names, name_map, frame["id"],
                                    scale=(frame["width"] / image["width"], frame["height"] / image["height"]))
            ours = frame["period"] is not None
            check_venue = venue if ours else (160.0, placeholder_width(160.0))  # mirroring doesn't hang on the length
            resolved = orient_label(label, frame["width"], frame["height"], check_venue, boundary_known=ours,
                                    angle=frame["angle"])
            if resolved is None:
                held_back.append({"frame": frame["id"], "why": "mirrored either way round: the clicks don't fit one ground"})
                continue
            if fit_equations(resolved) < MIN_FIT_EQUATIONS:
                held_back.append({"frame": frame["id"], "why": "too few clicks to check the fit"})
                continue
            if click_spread_m2(resolved, check_venue[0]) < MIN_CLICK_SPREAD_M2:
                held_back.append({"frame": frame["id"], "why": "clicks cover too little ground (one goal area): the rest would be guessed"})
                continue
            converted.append((frame, resolved, split_dir / image["file_name"], (image["width"], image["height"])))

    # Pass 2: one ground length per video of theirs (frames of our match already know theirs).
    videos = {}
    for frame, label, _, _ in converted:
        if frame["period"] is None:
            videos.setdefault(frame["video"], []).append((label, frame["width"], frame["height"]))
    video_lengths = {video: fit_video_length(frames) for video, frames in videos.items()}

    frames, labels = [], []
    for frame, label, image_file, exported_size in converted:
        if frame["period"] is None:
            length = video_lengths[frame["video"]]["length_m"]
            if length is None:
                held_back.append({"frame": frame["id"], "why": f"no ground length fits video {frame['video']!r}"})
                continue
            frame.update(length_m=length, width_m=placeholder_width(length), boundary_known=False)
        _write_image(image_file, out_dir / frame["file"], (frame["width"], frame["height"]), exported_size)
        frames.append(frame)
        labels.append(label)

    length, width = venue if venue else (160.0, placeholder_width(160.0))
    (out_dir / "frames.json").write_text(json.dumps({"source": source, "scheme": scheme, "length_m": length,
                                                     "width_m": width, "frames": frames}, indent=1))
    (out_dir / "labels.json").write_text(json.dumps({"labels": labels}, indent=1))
    return {"out_dir": str(out_dir), "source": source, "frames": len(frames),
            "our_match_frames": sum(frame["period"] is not None for frame in frames),
            "wings_swapped": sum("wings swapped" in label["note"] for label in labels),
            "turned_half_round": sum("turned half round" in label["note"] for label in labels),
            "video_lengths": video_lengths, "held_back": held_back,
            "their_points_not_in_our_schema": sorted(unmapped)}


def _frame_record(image: dict, source: str, original_size: tuple[int, int] | None,
                  offsets: dict[int, float] | None, angle: str) -> dict:
    """Our frame record for an imported image. Frames named like ours take their angle and moment from
    the name; others take `angle` and are grouped by the video their name points to."""
    width, height = original_size or (image["width"], image["height"])
    stem = image["file_name"].split(".rf.")[0]
    ours = OUR_FRAME_NAME.match(stem)
    if ours and offsets:
        angle = ANGLES[int(ours["angle"]) - 1]
        video_s = int(ours["seconds"]) + int(ours["hundredths"]) / 100
        identifier = frame_id(angle, video_s)
        return {"id": f"{source}-{identifier}", "file": f"{source}-{identifier}.jpg", "angle": angle,
                "video_s": video_s, "period": _period(video_s, offsets), "width": width, "height": height,
                "source": source}
    video = VIDEO_OF_FRAME.match(stem)
    video_name = video["video"] + (video["extension"] or "") if video else stem
    return {"id": f"{source}-{stem}", "file": f"{source}-{stem}.jpg", "angle": angle, "video_s": None,
            "period": None, "video": video_name, "width": width, "height": height,
            "source": source}


def _write_image(source: Path, target: Path, size: tuple[int, int], exported_size: tuple[int, int]) -> None:
    """Copy the image, stretching it back to the size it was taken at if the export resized it."""
    if size == exported_size:
        shutil.copy2(source, target)
    else:
        run_ffmpeg(["-i", str(source), "-vf", f"scale={size[0]}:{size[1]}", "-q:v", "3", str(target)])
