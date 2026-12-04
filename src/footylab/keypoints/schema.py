"""AFL ground keypoints: one shared schema, in metres, for all four camera angles.

Ground coordinates (metres): the origin is the centre of the ground, x runs along it towards the
R goal and y across it towards the far wing.
- L end: the goal the behind_left camera stands behind; R end: the behind_right camera's goal.
- near wing: the wing the side camera (angle 2) and the broadcast camera film from (y < 0).
  Checked at the MCG (2025 R1): the ground logos on the near wing show on the right of the
  behind_left view and on the left of the behind_right view, as this convention predicts.

Markings (Laws of Australian Football 2025, law 3): goal posts 6.4 m apart with behind posts a
further 6.4 m out, on one straight goal/behind line; a goal square 9 m deep; a 50 m centre
square; 3 m and 10 m centre circles split by a line parallel to the goal lines; and an arc 50 m
from the centre of each goal line. Ground length (goal line to goal line) and width vary by
venue and come from the transactions (VENUE_LENGTH, VENUE_WIDTH); the MCG is 160 x 141 m.

Keypoint kinds, which decide how a labeller places them and whether they fit the homography:
- intersection: two painted lines meet (a square's corner, a post's base). Click it exactly.
- on_line: a defined point on one painted line (an arc, the middle of a square's side). Only its
  distance across the line is used: the fit slides a placed on_line point along its line to the
  defined spot, because nobody can see where 25 degrees round an arc is. `along` is the line's
  direction there (a unit vector in metres).
- boundary: a 50 m arc meets the boundary line. Its image position is a real intersection, but
  its ground position depends on the venue's boundary shape (modelled as an ellipse), so it is
  labelled for the detector and never used to fit the homography.

Names never contain the words "left" or "right": rf-detr reads those as horizontal-flip pairs,
and an image flip swaps the ends in a side view but the wings in a behind-goal view.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

GOAL_POST_GAP_M = 6.4
BEHIND_POST_Y_M = GOAL_POST_GAP_M / 2 + GOAL_POST_GAP_M  # 9.6 m from the centre of the goal line
GOAL_SQUARE_DEPTH_M = 9.0
CENTRE_SQUARE_HALF_M = 25.0
OUTER_CIRCLE_RADIUS_M = 5.0
INNER_CIRCLE_RADIUS_M = 1.5
ARC_RADIUS_M = 50.0
ARC_KEYPOINT_ANGLES_DEG = (25.0, 50.0)  # either side of the ground's long axis, plus the arc's centre

KINDS = ("intersection", "on_line", "boundary")
FIT_KINDS = ("intersection", "on_line")
SCHEMA_VERSION = 2  # 2: on_line points carry `along`, their line's direction


@dataclass(frozen=True)
class Keypoint:
    name: str
    x: float
    y: float
    kind: str
    description: str
    along: tuple[float, float] | None = None  # on_line points: the line's direction at the point


def _tangent_round(centre_x: float, x: float, y: float) -> tuple[float, float]:
    """Unit direction along a circle centred on (centre_x, 0), at the point (x, y)."""
    radius = math.hypot(x - centre_x, y)
    return (round(-y / radius, 6), round((x - centre_x) / radius, 6))


@dataclass(frozen=True)
class GroundLine:
    """A marking as a polyline in metres. `painted` is False for the modelled boundary."""

    name: str
    points: list[tuple[float, float]]
    painted: bool = True


def boundary_half_width(x: float, length: float, width: float) -> float:
    """Half the ground's width at x on the elliptical boundary model, never inside the behind posts."""
    across = 1 - (x / (length / 2)) ** 2
    return max(width / 2 * math.sqrt(max(across, 0.0)), BEHIND_POST_Y_M)


def arc_meets_boundary_deg(length: float, width: float) -> float:
    """Angle from the long axis (seen from the goal) where the 50 m arc reaches the boundary ellipse."""
    def outside(angle_deg: float) -> bool:
        angle = math.radians(angle_deg)
        x = length / 2 - ARC_RADIUS_M * math.cos(angle)
        y = ARC_RADIUS_M * math.sin(angle)
        return (x / (length / 2)) ** 2 + (y / (width / 2)) ** 2 > 1

    inside_deg, outside_deg = 0.0, 90.0
    for _ in range(50):  # bisection to well under a millimetre
        middle = (inside_deg + outside_deg) / 2
        if outside(middle):
            outside_deg = middle
        else:
            inside_deg = middle
    return inside_deg


def _end_keypoints(end: str, length: float, width: float) -> list[Keypoint]:
    toward = 1 if end == "R" else -1  # the direction of this end's goal from the centre
    goal_x = toward * length / 2
    square_x = goal_x - toward * GOAL_SQUARE_DEPTH_M
    half_gap = GOAL_POST_GAP_M / 2
    goal = f"the {end} goal"
    points = [
        Keypoint(f"{end}_behind_post_near", goal_x, -BEHIND_POST_Y_M, "intersection", f"base of {goal}'s near behind post"),
        Keypoint(f"{end}_goal_post_near", goal_x, -half_gap, "intersection", f"base of {goal}'s near goal post"),
        Keypoint(f"{end}_goal_line_middle", goal_x, 0.0, "on_line", f"middle of {goal} line, between the goal posts",
                 along=(0.0, 1.0)),
        Keypoint(f"{end}_goal_post_far", goal_x, half_gap, "intersection", f"base of {goal}'s far goal post"),
        Keypoint(f"{end}_behind_post_far", goal_x, BEHIND_POST_Y_M, "intersection", f"base of {goal}'s far behind post"),
        Keypoint(f"{end}_square_near", square_x, -half_gap, "intersection", f"near front corner of {goal} square"),
        Keypoint(f"{end}_square_far", square_x, half_gap, "intersection", f"far front corner of {goal} square"),
        Keypoint(f"{end}_arc_middle", goal_x - toward * ARC_RADIUS_M, 0.0, "on_line",
                 f"where {goal}'s 50 m arc crosses the ground's long axis", along=(0.0, 1.0)),
    ]
    for angle_deg in ARC_KEYPOINT_ANGLES_DEG:
        along = goal_x - toward * ARC_RADIUS_M * math.cos(math.radians(angle_deg))
        across = ARC_RADIUS_M * math.sin(math.radians(angle_deg))
        for wing, sign in (("near", -1), ("far", 1)):
            points.append(Keypoint(f"{end}_arc_{wing}_{angle_deg:.0f}", along, sign * across, "on_line",
                                   f"on {goal}'s 50 m arc, {angle_deg:.0f} degrees towards the {wing} wing",
                                   along=_tangent_round(goal_x, along, sign * across)))
    meets = math.radians(arc_meets_boundary_deg(length, width))
    along = goal_x - toward * ARC_RADIUS_M * math.cos(meets)
    across = ARC_RADIUS_M * math.sin(meets)
    for wing, sign in (("near", -1), ("far", 1)):
        points.append(Keypoint(f"{end}_arc_boundary_{wing}", along, sign * across, "boundary",
                               f"where {goal}'s 50 m arc meets the boundary on the {wing} wing"))
    return points


def _centre_keypoints() -> list[Keypoint]:
    half = CENTRE_SQUARE_HALF_M
    radius = OUTER_CIRCLE_RADIUS_M
    return [
        Keypoint("centre_square_near_L", -half, -half, "intersection", "centre square corner, near wing, L end"),
        Keypoint("centre_square_near_R", half, -half, "intersection", "centre square corner, near wing, R end"),
        Keypoint("centre_square_far_R", half, half, "intersection", "centre square corner, far wing, R end"),
        Keypoint("centre_square_far_L", -half, half, "intersection", "centre square corner, far wing, L end"),
        Keypoint("centre_square_side_L", -half, 0.0, "on_line", "middle of the centre square's L side", along=(0.0, 1.0)),
        Keypoint("centre_square_side_R", half, 0.0, "on_line", "middle of the centre square's R side", along=(0.0, 1.0)),
        Keypoint("centre_square_side_near", 0.0, -half, "on_line", "middle of the centre square's near side",
                 along=(1.0, 0.0)),
        Keypoint("centre_square_side_far", 0.0, half, "on_line", "middle of the centre square's far side",
                 along=(1.0, 0.0)),
        Keypoint("centre_circle_near", 0.0, -radius, "intersection", "the centre line meets the 10 m circle, near wing"),
        Keypoint("centre_circle_far", 0.0, radius, "intersection", "the centre line meets the 10 m circle, far wing"),
        Keypoint("centre_circle_L", -radius, 0.0, "on_line", "the 10 m circle on the long axis, L side",
                 along=(0.0, 1.0)),
        Keypoint("centre_circle_R", radius, 0.0, "on_line", "the 10 m circle on the long axis, R side",
                 along=(0.0, 1.0)),
    ]


def ground_keypoints(length: float, width: float) -> list[Keypoint]:
    """Every keypoint in schema order (the order of the COCO keypoint vector)."""
    _check_dimensions(length, width)
    return [*_centre_keypoints(), *_end_keypoints("L", length, width), *_end_keypoints("R", length, width)]


def _swap_words(name: str, pairs: dict[str, str]) -> str:
    return "_".join(pairs.get(word, word) for word in name.split("_"))


def swap_wings(name: str) -> str:
    """The same mark on the other wing (our names use near/far only for the wings)."""
    return _swap_words(name, {"near": "far", "far": "near"})


def turn_half_round(name: str) -> str:
    """The mark the ground's half-turn symmetry puts in this one's place: other end, other wing.
    Renaming every keypoint this way is the same as turning the ground 180 degrees, (x, y) -> (-x, -y)."""
    return _swap_words(name, {"near": "far", "far": "near", "L": "R", "R": "L"})


def fit_only_points() -> dict[str, tuple[float, float]]:
    """Exact ground positions of marks other labellers clicked that aren't among our keypoints:
    the centre bounce spot and where the centre line crosses the inner circle. Imported labels use
    them to help fit a frame (as intersections); they are never exported."""
    return {"centre_bounce_spot": (0.0, 0.0),
            "centre_inner_circle_near": (0.0, -INNER_CIRCLE_RADIUS_M),
            "centre_inner_circle_far": (0.0, INNER_CIRCLE_RADIUS_M)}


def _circle(radius: float, steps: int = 72) -> list[tuple[float, float]]:
    return [(radius * math.cos(2 * math.pi * i / steps), radius * math.sin(2 * math.pi * i / steps))
            for i in range(steps + 1)]


def ground_lines(length: float, width: float) -> list[GroundLine]:
    """The markings as polylines, for drawing the ground template over a frame."""
    _check_dimensions(length, width)
    half = CENTRE_SQUARE_HALF_M
    lines = [
        GroundLine("centre_square", [(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half)]),
        GroundLine("outer_circle", _circle(OUTER_CIRCLE_RADIUS_M)),
        GroundLine("inner_circle", _circle(INNER_CIRCLE_RADIUS_M, steps=36)),
        GroundLine("centre_line", [(0.0, -OUTER_CIRCLE_RADIUS_M), (0.0, OUTER_CIRCLE_RADIUS_M)]),
    ]
    meets_deg = arc_meets_boundary_deg(length, width)
    for end, toward in (("L", -1), ("R", 1)):
        goal_x = toward * length / 2
        square_x = goal_x - toward * GOAL_SQUARE_DEPTH_M
        half_gap = GOAL_POST_GAP_M / 2
        lines.append(GroundLine(f"{end}_goal_line", [(goal_x, -BEHIND_POST_Y_M), (goal_x, BEHIND_POST_Y_M)]))
        lines.append(GroundLine(f"{end}_goal_square",
                                [(goal_x, -half_gap), (square_x, -half_gap), (square_x, half_gap), (goal_x, half_gap)]))
        arc = []
        steps = 60
        for i in range(steps + 1):
            angle = math.radians(-meets_deg + 2 * meets_deg * i / steps)
            arc.append((goal_x - toward * ARC_RADIUS_M * math.cos(angle), ARC_RADIUS_M * math.sin(angle)))
        lines.append(GroundLine(f"{end}_arc", arc))
    for wing, sign in (("near", -1), ("far", 1)):
        steps = 160
        xs = [-length / 2 + length * i / steps for i in range(steps + 1)]
        lines.append(GroundLine(f"boundary_{wing}", [(x, sign * boundary_half_width(x, length, width)) for x in xs],
                                painted=False))
    return lines


def _check_dimensions(length: float, width: float) -> None:
    # Law 3.2: 135-185 m long and 110-155 m wide.
    if not (135 <= length <= 185 and 110 <= width <= 155):
        raise ValueError(f"Ground {length} x {width} m is outside the laws' 135-185 m by 110-155 m.")


def schema_document(length: float, width: float, venue: str | None = None) -> dict:
    """The schema as JSON-ready data: what the labelling page and the dataset export read."""
    keypoints = ground_keypoints(length, width)
    return {
        "schema_version": SCHEMA_VERSION,
        "venue": venue,
        "length_m": length,
        "width_m": width,
        "coordinates": "metres from the centre; +x towards the R goal (behind_right camera's), +y towards the far wing",
        "kinds": {
            "intersection": "two painted lines meet: click it exactly",
            "on_line": "a set point on one painted line: only its distance across the line counts; the fit slides it along",
            "boundary": "an arc meets the boundary: labelled, never used to fit (the boundary shape varies by venue)",
        },
        "keypoints": [{**asdict(point), "x": round(point.x, 3), "y": round(point.y, 3)} for point in keypoints],
        "lines": [{"name": line.name, "painted": line.painted,
                   "points": [[round(x, 3), round(y, 3)] for x, y in line.points]} for line in ground_lines(length, width)],
    }
