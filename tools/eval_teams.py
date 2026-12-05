"""Score the teams stored by `footylab objects teams` against hand labels.

    python tools/eval_teams.py <labels_by_box.json> [--db warehouse/footylab.duckdb] [--start 3678.67 --end 3735.67]

The labels file lists hand-labelled detections by camera, time and box (labels: gws, mel, umpire or
unclear; teams are matched by name: gws -> a team containing "GWS", mel -> "Melbourne"). Each label is
attached to the stored detection at the same camera and time whose box overlaps it most (IoU >= 0.5),
so it survives re-tracking. Reports the share of team-labelled detections whose stored team is right,
per camera and by box height, and how many umpires are called umpires.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from footylab.objects.track import objects_in_window
from footylab.warehouse import connect, resolve_db_path

TEAM_OF_LABEL = {"gws": "GWS", "mel": "Melbourne"}  # a label's team, as part of the stored squad name


def overlap(a: list[float], b: list[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return width * height / (area(a) + area(b) - width * height)


def stored_team_of_labels(labels: list[dict], rows: list[dict]) -> list[tuple[dict, str | None]]:
    """(label, stored team of the matching detection, or None when nothing overlaps enough)."""
    by_place = defaultdict(list)
    for row in rows:
        by_place[(row["angle"], round(row["video_s"], 2))].append(row)
    matched = []
    for label in labels:
        candidates = [(overlap(label["box"], [row[k] for k in ("x1", "y1", "x2", "y2")]), row)
                      for row in by_place.get((label["angle"], round(label["video_s"], 2)), [])]
        best_overlap, best_row = max(candidates, key=lambda pair: pair[0], default=(0.0, None))
        matched.append((label, best_row.get("team") if best_row is not None and best_overlap >= 0.5 else None))
    return matched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    parser.add_argument("--db", help="database file (default: $FOOTYLAB_DB or warehouse/footylab.duckdb)")
    parser.add_argument("--start", type=float, default=3678.67, help="window start, match video seconds")
    parser.add_argument("--end", type=float, default=3735.67, help="window end, match video seconds")
    args = parser.parse_args()

    document = json.loads(args.labels.read_text())
    with connect(resolve_db_path(args.db), read_only=True) as con:
        rows = objects_in_window(con, document["match_id"], args.start, args.end)
    by_camera, by_height, umpires = defaultdict(list), defaultdict(list), []
    for label, team in stored_team_of_labels(document["labels"], rows):
        if label["label"] == "umpire":
            umpires.append(team == "umpire")
        if label["label"] not in TEAM_OF_LABEL:
            continue
        right = team is not None and TEAM_OF_LABEL[label["label"]] in team
        by_camera[label["angle"]].append(right)
        height = "under 35 px" if label["box_px"] < 35 else "35-59 px" if label["box_px"] < 60 else "60 px or more"
        by_height[height].append(right)
    every = [right for rights in by_camera.values() for right in rights]
    share = lambda rights: f"{sum(rights) / len(rights):.0%} (n={len(rights)})"
    print(f"team-labelled detections right: {share(every)}")
    for camera, rights in sorted(by_camera.items()):
        print(f"  {camera:13s} {share(rights)}")
    for height, rights in sorted(by_height.items()):
        print(f"  {height:13s} {share(rights)}")
    print(f"umpires called umpire: {sum(umpires)}/{len(umpires)}")


if __name__ == "__main__":
    main()
