"""Training data for a small jersey-number classifier, from the whole-match Qwen reads.

Train/val: crops resized to 64 x 96 (h x w). A confident Qwen read (p >= 0.9) labels a crop with its number ('' = no
legible number; at most NONE_KEEP of those, at random); a crop Qwen was unsure of is labelled '' too (not legible
enough to trust; at most UNSURE_KEEP, at random), so the model learns to hold back where Qwen did. Split by quarter: Q1-Q3 train, Q4 val. Crops within
EXCLUDE_S of a hand-labelled crop are left out, so the hand labels stay an independent test.
Test: the 197 owner-labelled side crops (batch1), with the owner's number ('' for none) and 'unsure'; and, to
score whole tracks as score_reads.py does, every crop of the earlier 26-bounce run (crops.json, crops/), whose
labelled tracks' time spans (plus EXCLUDE_S) are also left out of training.
Writes <JERSEY_DIR>/small/dataset.npz. Run with the cv extra installed (OpenCV). Environment: JERSEY_DIR (default
outputs/jersey: the crops, reads and hand labels), CROPS (default match10/all, relative to it: the crops cut at
10 fps by make_match_crops.py, aligned with the tracks) and READS (default reads_match10_qwen4b.json).
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

JERSEY = Path(os.environ.get("JERSEY_DIR", "outputs/jersey"))
OUT = JERSEY / "small"
SIZE = (96, 64)            # cv2 (w, h)
NONE_KEEP, UNSURE_KEEP, EXCLUDE_S, MIN_P = 15000, 15000, 10.0, 0.9
rng = np.random.default_rng(0)


def load(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    shrinking = image.shape[0] > SIZE[1]
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


CROPS = JERSEY / os.environ.get("CROPS", "match10/all")
crops = json.loads((CROPS / "crops.json").read_text())
crops = crops["items"] if isinstance(crops, dict) else crops
reads = json.loads((JERSEY / os.environ.get("READS", "reads_match10_qwen4b.json")).read_text())
chosen = {c["id"]: c for c in json.loads((JERSEY / "batch1/chosen.json").read_text())}
labels = {p.stem: json.loads(p.read_text()) for p in (JERSEY / "batch1/labels-db/numbers").glob("*.json")}
bounce_crops = json.loads((JERSEY / "crops.json").read_text())
labelled_tracks = {(chosen[c]["window"], chosen[c]["track_id"]) for c in labels}
spans = []   # (start, end) of every labelled track's crops
for window, track in labelled_tracks:
    times = [c["video_s"] for c in bounce_crops if c["window"] == window and c["track_id"] == track]
    spans.append((min(times) - EXCLUDE_S, max(times) + EXCLUDE_S))


def near_labels(t: float) -> bool:
    return any(start <= t <= end for start, end in spans)

numbers, nones, unsure = [], [], []
for crop in crops:
    read = reads.get(crop["id"])
    if read is None or near_labels(crop["video_s"]):
        continue
    number = str(read["number"]).lstrip("0")
    if number and not (number.isdigit() and 1 <= int(number) <= 99):
        continue              # AFL numbers run 1-99: anything else is a misread
    if read["p"] < MIN_P:
        unsure.append((crop, ""))
    elif number:
        numbers.append((crop, number))
    else:
        nones.append((crop, ""))


def sample(items: list, count: int) -> list:
    return [items[i] for i in rng.choice(len(items), min(count, len(items)), replace=False)]


keep = numbers + sample(nones, NONE_KEEP) + sample(unsure, UNSURE_KEEP)
print(f"{len(numbers)} numbered + {min(NONE_KEEP, len(nones))} none + {min(UNSURE_KEEP, len(unsure))} unsure crops")

def crop_path(crop: dict) -> Path:
    """match/all keeps every camera's crops in one folder; match10 keeps them per camera (match10/<angle>/crops)."""
    shared = CROPS / "crops"
    return (shared if shared.exists() else CROPS.parent / crop["angle"] / "crops") / f"{crop['id']}.png"


images = np.stack([load(crop_path(crop)) for crop, _ in keep])
period = np.array([int(crop["id"][1]) for crop, _ in keep])
test_ids = sorted(labels)
# the crops themselves (crops/), not batch1/crops/, which holds the labelling page's enlarged 300 x 600 renders
test_images = np.stack([load(JERSEY / "crops" / f"{c}.png") for c in test_ids])
test_numbers = np.array([("" if labels[c]["number"] == "none" else labels[c]["number"].lstrip("0")) for c in test_ids])
OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "dataset.npz", images=images, numbers=np.array([n for _, n in keep]), period=period,
                    angle=np.array([crop["angle"] for crop, _ in keep]), box_px=np.array([crop["box_px"] for crop, _ in keep]),
                    test_images=test_images, test_numbers=test_numbers,
                    test_unsure=np.array([bool(labels[c]["unsure"]) for c in test_ids]), test_ids=np.array(test_ids),
                    bounce_images=np.stack([load(JERSEY / "crops" / f"{c['id']}.png") for c in bounce_crops]),
                    bounce_ids=np.array([c["id"] for c in bounce_crops]))
print("train", int((period < 4).sum()), "val", int((period == 4).sum()), "test", len(test_ids))
