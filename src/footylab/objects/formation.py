"""Where players must stand at a centre bounce, as zones of the ground, and how many of each team
each zone holds.

Laws of Australian Football 2025, Law 13.1 and Diagram 2 (the "6-6-6" starting positions, since 2019).
Before the field umpire starts their approach to the centre circle, each team of 18 has:
  - six players in each area between a 50 m arc and the boundary (L_arc, R_arc), at least one of them
    in that end's goal square (dropped from 2026);
  - four players in the 50 m centre square, one of them the ruck, inside the ten-metre circle on their
    team's defensive half;
  - one player in each wing: the 50 m wide band across the ground either side of the centre square,
    out to the boundary (near_wing, far_wing);
  - nobody else between the arcs ("between").
Before 2019 only the centre square was limited (four players a team).

Ground coordinates are those of keypoints.schema: metres from the centre, x along the ground (the L
goal at -length/2), y across it (the near wing negative).
"""

from __future__ import annotations

import math

from footylab.keypoints.schema import (ARC_RADIUS_M, CENTRE_SQUARE_HALF_M, GOAL_POST_GAP_M, GOAL_SQUARE_DEPTH_M,
                                    OUTER_CIRCLE_RADIUS_M, boundary_half_width)

ZONES = ("L_arc", "R_arc", "centre_square", "near_wing", "far_wing", "between", "outside")
SIX_SIX_SIX_FROM = 2019
GOAL_SQUARE_RULE_UNTIL = 2025


def zone_of(x: float, y: float, length_m: float, width_m: float) -> str:
    """The starting-position zone a ground position falls in."""
    if abs(y) > boundary_half_width(x, length_m, width_m) or abs(x) > length_m / 2:
        return "outside"
    for end, goal_x in (("L", -length_m / 2), ("R", length_m / 2)):
        if math.hypot(x - goal_x, y) <= ARC_RADIUS_M:
            return f"{end}_arc"
    if abs(x) <= CENTRE_SQUARE_HALF_M:
        if abs(y) <= CENTRE_SQUARE_HALF_M:
            return "centre_square"
        return "near_wing" if y < 0 else "far_wing"
    return "between"


def goal_square_of(x: float, y: float, length_m: float) -> str | None:
    """'L' or 'R' if the position is inside that end's goal square, else None."""
    for end, goal_x in (("L", -length_m / 2), ("R", length_m / 2)):
        if abs(y) <= GOAL_POST_GAP_M / 2 and 0 <= (x - goal_x) * (1 if end == "L" else -1) <= GOAL_SQUARE_DEPTH_M:
            return end
    return None


def in_ten_metre_circle(x: float, y: float) -> bool:
    return math.hypot(x, y) <= OUTER_CIRCLE_RADIUS_M


def players_per_team(season: int) -> dict[str, int | None]:
    """How many players of one team (of 18) each zone holds at a centre bounce in a season; None where
    the laws set no number."""
    if season >= SIX_SIX_SIX_FROM:
        return {"L_arc": 6, "R_arc": 6, "centre_square": 4, "near_wing": 1, "far_wing": 1, "between": 0}
    return {"L_arc": None, "R_arc": None, "centre_square": 4, "near_wing": None, "far_wing": None, "between": None}


def goal_square_required(season: int) -> bool:
    """Must each team have a player in each goal square at a centre bounce?"""
    return SIX_SIX_SIX_FROM <= season <= GOAL_SQUARE_RULE_UNTIL


def ruck_team_end(x: float) -> str:
    """The end a ruck in the ten-metre circle defends: rucks start on their own defensive half."""
    return "L" if x < 0 else "R"
