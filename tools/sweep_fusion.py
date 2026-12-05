"""Coarse sweep of objects.fuse settings against hand-labelled windows at once (bounces 12 and 16 by default).

    python tools/sweep_fusion.py [--db ...]

For each setting: per window, ground tracks holding hand-labelled detections of both teams (mixing), confirmed
players a moment, and share seen by 2+ cameras; pooled mixing over the windows. Mixing alone rewards splitting
people into more, shorter tracks, so compare track counts (tools/eval_fusion.py) before adopting a setting.
The label files are tools/eval_teams.py's format (outputs/teams/...).
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
import footylab.objects.fuse as fusion  # noqa: E402
from eval_fusion import _tracks_mixing_labelled_teams  # noqa: E402

from footylab.objects.track import objects_in_window  # noqa: E402
from footylab.warehouse import connect, resolve_db_path  # noqa: E402

WINDOWS = {"CB 12": ("outputs/teams/labels_by_box.json", 3678.67, 3740.67),
           "CB 16": ("outputs/teams/batch2/labels_by_box.json", 4290.38, 4352.38)}
GRID = {"MERGE_M": (4.0, 5.0, 6.0), "LINK_BONUS_M": (2.0, 4.0), "KEEP_M": (4.0, 8.0), "FOLLOW_M": (2.0, 3.0)}

parser = argparse.ArgumentParser()
parser.add_argument("--db")
args = parser.parse_args()
data = {}
with connect(resolve_db_path(args.db), read_only=True) as con:
    for name, (labels, start, end) in WINDOWS.items():
        data[name] = (objects_in_window(con, 166431312, start, end), json.loads(Path(labels).read_text())["labels"])
defaults = {key: getattr(fusion, key) for key in GRID}
print("defaults:", defaults)
results = []
for values in itertools.product(*GRID.values()):
    setting = dict(zip(GRID, values))
    for key, value in setting.items():
        setattr(fusion, key, value)
    line, mixed_total, labelled_total = [], 0, 0
    for name, (rows, labels) in data.items():
        people = [p for p in fusion.fuse(rows) if p["track_id"] is not None]
        mixed, labelled = _tracks_mixing_labelled_teams(labels, rows, people)
        moments = {p["video_s"] for p in people}
        players = sum(p["role"] == "player" for p in people) / len(moments)
        two = np.mean([p["cameras"] >= 2 for p in people])
        line.append(f"{name}: mixing {mixed:2d}/{labelled:2d} players {players:4.1f} 2+cams {two:.2f}")
        mixed_total, labelled_total = mixed_total + mixed, labelled_total + labelled
    results.append((mixed_total / labelled_total, setting, line))
    print(f"{setting} | pooled mixing {mixed_total}/{labelled_total} = {mixed_total / labelled_total:.0%} | " + " | ".join(line), flush=True)
for key, value in defaults.items():
    setattr(fusion, key, value)
