"""Check every centre bounce against the laws' starting positions, without hand labels.

    python tools/eval_bounces.py [--db ...] [--match 166431312] [--season 2025]

Before each bounce (from 2 s to 0.5 s before its transaction time) the fused players (objects.fuse, ground
tracks confirmed) should stand 12 / 12 / 8 / 2 / 2 in the L arc / R arc / centre square / near wing / far wing,
nobody else between the arcs, and each zone split evenly between the teams (6/6, 4/4, 1/1: Law 13.1). Per bounce:
- players per zone (mean over the moments) and how far the counts are from the law (sum of absolute gaps);
- the team split per zone from the stored teams (`footylab objects teams`): the share of players in a zone on its
  less common team, which the law puts at 0.5; a split near 0 means the teams were not told apart there.
Bounces with no fused players stored are listed as missing.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from footylab import sync
from footylab.keypoints.frames import venue_dimensions
from footylab.objects.formation import players_per_team, zone_of
from footylab.objects.fuse import fuse
from footylab.objects.track import objects_in_window
from footylab.warehouse import connect, resolve_db_path

ZONES = ("L_arc", "R_arc", "centre_square", "near_wing", "far_wing", "between")
BEFORE_S = (2.0, 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", help="database file (default: $FOOTYLAB_DB or warehouse/footylab.duckdb)")
    parser.add_argument("--match", type=int, default=166431312)
    parser.add_argument("--season", type=int, default=2025)
    args = parser.parse_args()

    law = {zone: 2 * (players_per_team(args.season)[zone] or 0) for zone in ZONES}
    print("bounce            " + "  ".join(f"{zone[:8]:>8s}" for zone in ZONES) + "   gap | team split per zone (0.5 = even)")
    print("law               " + "  ".join(f"{law[zone]:8d}" for zone in ZONES))
    gaps, splits = [], defaultdict(list)
    with connect(resolve_db_path(args.db), read_only=True) as con:
        _, length_m, width_m = venue_dimensions(con, args.match)
        offsets = sync.period_offsets(con, args.match)
        bounces = [(period, secs, secs + offsets[period]) for period, times in sorted(sync.centre_bounce_times(con, args.match).items())
                   for secs in times]
        for number, (period, secs, bounce_s) in enumerate(bounces, 1):
            rows = objects_in_window(con, args.match, bounce_s - BEFORE_S[0] - 1.0, bounce_s)
            label = f"CB {number:2d} Q{period} {int(secs) // 60:2d}:{int(secs) % 60:02d}"
            people = [p for p in fuse(rows) if p["track_id"] is not None and p["role"] == "player"
                      and bounce_s - BEFORE_S[0] <= p["video_s"] <= bounce_s - BEFORE_S[1]]
            if not people:
                print(f"{label}  missing")
                continue
            moments = len({p["video_s"] for p in people})
            counts = Counter(zone_of(p["x"], p["y"], length_m, width_m) for p in people)
            mean = {zone: counts[zone] / moments for zone in ZONES}
            gap = sum(abs(mean[zone] - law[zone]) for zone in ZONES)
            gaps.append(gap)
            split_text = []
            for zone in ("L_arc", "R_arc", "centre_square"):
                teams = Counter(p["team"] for p in people if p["team"] not in (None, "umpire")
                                and zone_of(p["x"], p["y"], length_m, width_m) == zone)
                if sum(teams.values()):
                    minority = (min(teams.values()) if len(teams) == 2 else 0) / sum(teams.values())
                    splits[zone].append(minority)
                    split_text.append(f"{zone[:6]} {minority:.2f}")
            print(f"{label}  " + "  ".join(f"{mean[zone]:8.1f}" for zone in ZONES) + f"  {gap:5.1f} | " + "  ".join(split_text))
    if gaps:
        print(f"\n{len(gaps)} bounces: gap from the law median {np.median(gaps):.1f} players (12+12+8+2+2 = 36); "
              + "  ".join(f"{zone} split median {np.median(values):.2f}" for zone, values in splits.items()))


if __name__ == "__main__":
    main()
