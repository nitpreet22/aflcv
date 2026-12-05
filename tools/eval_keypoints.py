"""Evaluate a trained ground keypoint model on a dataset split, the way it will be used.

    python tools/eval_keypoints.py <checkpoint.pth> <dataset_dir> <out_dir> [--split valid]

For every image in the split (from `footylab keypoints export`):
- keypoints: of the keypoints labelled visible, how many the model finds (findable >= 0.5) and how
  far its points are from the labels, in pixels;
- ground fit: a homography from the found keypoints (RANSAC, so one bad point can't drag it), then
  where the labelled keypoints land under it: pixel error, and ground error in metres (each
  labelled pixel mapped back to the ground and compared with the keypoint's true position).
  This is what player projection will inherit.
- skipped frames (no ground): whether the model wrongly finds ground there.
Writes metrics.json and an overlay per image (labels in yellow, the predicted template in pink).
behind_right frames are exported named as if seen from behind the L goal (dataset.NAMED_FROM_BEHIND_L_GOAL);
labels and predictions share that naming, and turning the ground 180 degrees changes no error in metres.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from footylab.ground.model import predict_keypoints as predict
from footylab.keypoints.geometry import project
from footylab.keypoints.schema import ground_keypoints, ground_lines

FINDABLE = 0.5
RANSAC_PX = 8.0
MIN_FOUND_FOR_FIT = 4


def ground_fit(found_ground: np.ndarray, found_image: np.ndarray) -> np.ndarray | None:
    if len(found_ground) < MIN_FOUND_FOR_FIT:
        return None
    homography, _ = cv2.findHomography(found_ground.astype(np.float32), found_image.astype(np.float32),
                                       cv2.RANSAC, RANSAC_PX)
    return homography


def draw(image: np.ndarray, homography, labelled: np.ndarray, lines) -> np.ndarray:
    out = image.copy()
    if homography is not None:
        for line in lines:
            pixels, in_front = project(homography, line.points)
            pixels = pixels[in_front & (np.abs(pixels) < 1e5).all(axis=1)]
            if len(pixels) > 1:
                cv2.polylines(out, [np.round(pixels).astype(np.int32)], False, (210, 95, 255), 2, cv2.LINE_AA)
    for x, y in labelled:
        cv2.circle(out, (int(x), int(y)), 7, (0, 220, 255), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--length", type=float, default=160.0)
    parser.add_argument("--width", type=float, default=141.0)
    parser.add_argument("--refine", action="store_true",
                        help="also refine each fit against the frame's painted lines (ground.refine) and score both")
    args = parser.parse_args()

    from rfdetr import from_checkpoint

    model = from_checkpoint(args.checkpoint, device="cpu")
    schema = ground_keypoints(args.length, args.width)
    ground = np.array([[point.x, point.y] for point in schema])
    lines = ground_lines(args.length, args.width)
    coco = json.loads((args.dataset_dir / args.split / "_annotations.coco.json").read_text())
    annotation_by_image = {a["image_id"]: a for a in coco["annotations"]}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frames, keypoint_errors, recalls, ground_errors_px, ground_errors_m, false_ground = [], [], [], [], [], []
    for image_info in coco["images"]:
        image = cv2.imread(str(args.dataset_dir / args.split / image_info["file_name"]))
        prediction = predict(model, image)
        annotation = annotation_by_image.get(image_info["id"])
        row = {"frame": image_info["file_name"], "angle": image_info["extra"]["angle"]}
        if annotation is None:  # skipped frame: no ground in view
            found = 0 if prediction is None else int((prediction[:, 2] >= FINDABLE).sum())
            row["skipped_frame_keypoints_found"] = found
            false_ground.append(found >= MIN_FOUND_FOR_FIT)
            frames.append(row)
            continue

        labels = np.array(annotation["keypoints"], dtype=float).reshape(-1, 3)
        visible = labels[:, 2] == 2
        found = np.zeros(len(schema), bool) if prediction is None else prediction[:, 2] >= FINDABLE
        both = visible & found
        recall = float(both.sum() / max(visible.sum(), 1))
        errors = np.linalg.norm(prediction[both, :2] - labels[both, :2], axis=1) if both.any() else np.array([])
        recalls.append(recall)
        keypoint_errors.extend(errors.tolist())

        homography = None if prediction is None else ground_fit(ground[found], prediction[found, :2])
        if args.refine and homography is not None:
            from footylab.ground.refine import refine_homography

            refinement = refine_homography(image, homography, args.length, args.width,
                                           keypoints=(ground[found], prediction[found, :2]))
            labelled_ground = ground[labels[:, 2] > 0]
            back_before, _ = project(np.linalg.inv(homography), labels[labels[:, 2] > 0][:, :2])
            back_after, _ = project(np.linalg.inv(refinement.homography), labels[labels[:, 2] > 0][:, :2])
            row["refine"] = {"refined": refinement.refined, "on_line": [refinement.on_line_before, refinement.on_line_after],
                             "moved_px": refinement.moved_px,
                             "m_before": round(float(np.median(np.linalg.norm(back_before - labelled_ground, axis=1))), 2),
                             "m_after": round(float(np.median(np.linalg.norm(back_after - labelled_ground, axis=1))), 2)}
            homography = refinement.homography
        row.update({"labelled_visible": int(visible.sum()), "found": int(found.sum()), "recall": round(recall, 3),
                    "keypoint_error_px_median": None if not len(errors) else round(float(np.median(errors)), 1)})
        labelled = labels[labels[:, 2] > 0]
        if homography is not None:
            projected, _ = project(homography, ground[labels[:, 2] > 0])
            px = np.linalg.norm(projected - labelled[:, :2], axis=1)
            back, _ = project(np.linalg.inv(homography), labelled[:, :2])
            metres = np.linalg.norm(back - ground[labels[:, 2] > 0], axis=1)
            row.update({"ground_fit_px_median": round(float(np.median(px)), 1),
                        "ground_fit_m_median": round(float(np.median(metres)), 2),
                        "ground_fit_m_p90": round(float(np.percentile(metres, 90)), 2)})
            ground_errors_px.append(float(np.median(px)))
            ground_errors_m.append(float(np.median(metres)))
        else:
            row["ground_fit"] = "no fit (fewer than 4 keypoints found)"
        frames.append(row)
        cv2.imwrite(str(args.out_dir / image_info["file_name"]),
                    cv2.resize(draw(image, homography, labelled[:, :2], lines), (1280, 720)))

    annotated = [f for f in frames if "recall" in f]
    metrics = {
        "split": args.split, "images": len(frames), "annotated": len(annotated),
        "keypoint_recall_mean": round(float(np.mean(recalls)), 3) if recalls else None,
        "keypoint_error_px_median": round(float(np.median(keypoint_errors)), 1) if keypoint_errors else None,
        "ground_fit_frames": f"{len(ground_errors_px)} of {len(annotated)}",
        "ground_fit_px_median": round(float(np.median(ground_errors_px)), 1) if ground_errors_px else None,
        "ground_fit_m_median": round(float(np.median(ground_errors_m)), 2) if ground_errors_m else None,
        "skipped_frames_with_false_ground": f"{sum(false_ground)} of {len(false_ground)}",
        **({"refined_frames": sum(f["refine"]["refined"] for f in frames if "refine" in f),
            "ground_fit_m_median_before_refine": round(float(np.median([f["refine"]["m_before"] for f in frames if "refine" in f])), 2)}
           if args.refine else {}),
        "frames": frames,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: v for k, v in metrics.items() if k != "frames"}, indent=1))


if __name__ == "__main__":
    main()
