"""Check objects.fuse on a window without hand labels.

    python tools/eval_fusion.py [--db ...] [--match 166431312] [--start 3678.67 --end 3735.67] [--set MERGE_M=4 ...]

- over-merged: fused people holding two detections from one camera at one moment (always two people);
- players a moment: fused (confirmed ground tracks) against the camera that sees the most players;
- tracks: how many, their median length, how many span 80% of the window, share seen by 2+ cameras;
- team purity: per ground track, the share of its big side-camera detections (60 px or more, whose
  stored teams are the most reliable) on the track's majority team; ids swapping between opponents
  lower it. Needs `footylab objects teams`; biased upward if the fusion itself was gated by team.
- with --labels (tools/eval_teams.py's file): ground tracks holding hand-labelled detections of both
  teams, an independent check of ids swapping between opponents;
- formation: players per starting zone before each centre bounce in the window (objects.formation;
  the laws say 12 / 12 / 8 / 2 / 2 and nobody between the arcs).
- with --numbers: the fusion uses the window's stored jersey-number reads (objects.numbers, with the line-up if
  loaded), and reports how much of it is named and how many tracks the numbers joined.
--set overrides objects.fuse constants for an experiment.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import footylab.objects.fuse as fusion
from footylab import sync
from footylab.keypoints.frames import venue_dimensions
from footylab.objects import numbers as jersey
from footylab.objects.formation import zone_of
from footylab.objects.track import objects_in_window
from footylab.warehouse import connect, resolve_db_path

try:
    from eval_teams import overlap  # run as a script from tools/
except ImportError:
    from tools.eval_teams import overlap

BIG_PX = 60
FORMATION_ZONES = ("L_arc", "R_arc", "centre_square", "near_wing", "far_wing", "between")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", help="database file (default: $FOOTYLAB_DB or warehouse/footylab.duckdb)")
    parser.add_argument("--match", type=int, default=166431312)
    parser.add_argument("--start", type=float, default=3678.67, help="window start, match video seconds")
    parser.add_argument("--end", type=float, default=3735.67, help="window end, match video seconds")
    parser.add_argument("--labels", type=Path, help="hand labels by box (tools/eval_teams.py) for the swap check")
    parser.add_argument("--set", action="append", default=[], help="NAME=VALUE: override an objects.fuse constant")
    parser.add_argument("--numbers", action="store_true", help="fuse with the stored jersey-number reads")
    parser.add_argument("--join-numbers", action="store_true", help="with --numbers: the experimental joining too")
    args = parser.parse_args()
    for setting in args.set:
        name, value = setting.split("=")
        setattr(fusion, name, type(getattr(fusion, name))(value))

    with connect(resolve_db_path(args.db), read_only=True) as con:
        rows = objects_in_window(con, args.match, args.start, args.end)
        _, length_m, width_m = venue_dimensions(con, args.match)
        offsets = sync.period_offsets(con, args.match)
        bounces = [secs + offsets[period] for period, times in sync.centre_bounce_times(con, args.match).items()
                   for secs in times if args.start + 1.5 <= secs + offsets[period] <= args.end]
        identities = None
        if args.numbers:
            identities = jersey.track_identities(rows, jersey.load_reads(con, args.match, args.start, args.end),
                                                 jersey.load_roster(con, args.match))
    people = fusion.fuse(rows, identities=identities, join_numbers=args.join_numbers)
    confirmed = [person for person in people if person["track_id"] is not None]
    moments = sorted({person["video_s"] for person in people})

    over_merged = sum(any(count > 1 for count in Counter(rows[m]["angle"] for m in person["members"]).values())
                      for person in people)
    print(f"over-merged people: {over_merged}")

    players_now = Counter(person["video_s"] for person in confirmed if person["role"] == "player")
    camera_players = defaultdict(Counter)
    for row in rows:
        if row["role"] == "player" and row["ground_x"] is not None:
            camera_players[row["angle"]][round(row["video_s"], 2)] += 1
    best_camera = max(np.mean(list(counts.values())) for counts in camera_players.values())
    print(f"players a moment: fused {np.mean([players_now[t] for t in moments]):.1f}; the busiest camera alone {best_camera:.1f}")

    lengths = Counter(person["track_id"] for person in confirmed)
    print(f"tracks {len(lengths)}, median {np.median(list(lengths.values())) / _rate(moments):.1f} s, "
          f"spanning 80% of the window {sum(n >= 0.8 * len(moments) for n in lengths.values())}, "
          f"seen by 2+ cameras {np.mean([person['cameras'] >= 2 for person in confirmed]):.2f}")

    teams_by_track = defaultdict(list)
    for person in confirmed:
        teams_by_track[person["track_id"]].extend(
            rows[m]["team"] for m in person["members"]
            if rows[m]["angle"] == "side" and rows[m]["y2"] - rows[m]["y1"] >= BIG_PX and rows[m].get("team"))
    purity = [Counter(teams).most_common(1)[0][1] / len(teams) for teams in teams_by_track.values() if len(teams) >= 5]
    if purity:
        print(f"team purity (big side-camera detections): median {np.median(purity):.2f}, "
              f"tracks under 0.9: {sum(p < 0.9 for p in purity)}/{len(purity)}")

    if identities is not None:
        players = [p for p in confirmed if p["role"] == "player"]
        named_tracks = {p["track_id"] for p in players if p["identity"] is not None}
        print(f"numbers: {sum(i is not None for i in identities)} detections numbered; player moments named "
              f"{np.mean([p['identity'] is not None for p in players]):.2f}; tracks named {len(named_tracks)}; "
              f"players named in the window {len({p['identity'] for p in players if p['identity'] is not None})}")

    if args.labels:
        mixed, labelled = _tracks_mixing_labelled_teams(json.loads(args.labels.read_text())["labels"], rows, confirmed)
        print(f"ground tracks holding hand-labelled detections of both teams: {mixed}/{labelled}")

    for bounce_s in bounces:
        before = [p for p in confirmed if bounce_s - 2.0 <= p["video_s"] <= bounce_s - 0.5 and p["role"] == "player"]
        n = len({p["video_s"] for p in before}) or 1
        zones = Counter(zone_of(p["x"], p["y"], length_m, width_m) for p in before)
        print(f"formation before the bounce at {bounce_s:.1f} s: "
              + "  ".join(f"{zone} {zones[zone] / n:.1f}" for zone in FORMATION_ZONES))


def _tracks_mixing_labelled_teams(labels: list[dict], rows: list[dict], confirmed: list[dict]) -> tuple[int, int]:
    """(tracks with labelled detections of both teams, tracks with 2+ labelled detections)."""
    by_place = defaultdict(list)
    for index, row in enumerate(rows):
        by_place[(row["angle"], round(row["video_s"], 2))].append(index)
    label_of_row = {}
    for label in labels:
        if label["label"] not in ("gws", "mel"):
            continue
        candidates = [(overlap(label["box"], [rows[i][k] for k in ("x1", "y1", "x2", "y2")]), i)
                      for i in by_place.get((label["angle"], round(label["video_s"], 2)), [])]
        best_overlap, best_index = max(candidates, default=(0.0, None))
        if best_overlap >= 0.5:
            label_of_row[best_index] = label["label"]
    per_track = defaultdict(list)
    for person in confirmed:
        per_track[person["track_id"]].extend(label_of_row[m] for m in person["members"] if m in label_of_row)
    several = [teams for teams in per_track.values() if len(teams) >= 2]
    return sum(len(set(teams)) > 1 for teams in several), len(several)


def _rate(moments: list[float]) -> float:
    """Moments a second."""
    return (len(moments) - 1) / (moments[-1] - moments[0]) if len(moments) > 1 else 1.0


if __name__ == "__main__":
    main()
