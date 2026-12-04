"""A review video of tracked objects: the cameras along the top, and a top-down map of the ground below.

Each person carries their ground track id (objects.fuse: the cameras merged and tracked on the
ground) on the map and on every camera's box, so one player has one number and one colour
everywhere. Once `footylab objects teams` has run, a small square beside each person shows their stored
team: the two squads in TEAM_BADGES' colours, umpires yellow (use_teams also gates the fusion by team). Faint dots on the map are each camera's
own placement, in that camera's colour; where the cameras agree they sit under the person's marker.
Needs OpenCV (the cv extra) for drawing.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np

from footylab.ground.runner import read_frames
from footylab.keypoints.schema import ground_lines
from footylab.media import find_ffmpeg
from footylab.objects.fuse import fuse
from footylab.objects.team import UMPIRE
from footylab.objects.track import objects_in_window

TILE = (640, 360)          # each camera along the top
MAP = (1920, 720)          # the ground map below
CAMERA_COLOURS = {"side": (255, 200, 0), "behind_left": (0, 150, 255), "behind_right": (255, 0, 200)}  # BGR
BALL = (0, 235, 255)       # BGR yellow
TEAM_BADGES = ((40, 40, 230), (230, 160, 40))  # BGR red, blue: the two squads in name order; umpires BALL yellow
TRAIL_S = 1.0


def _track_colour(track_id: int | None) -> tuple[int, int, int]:
    if track_id is None:
        return (160, 160, 160)
    hue = (track_id * 47) % 180
    import cv2
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def _map_transform(length_m: float, width_m: float):
    """Ground metres -> map pixels, the ground filling the map with a margin; +y (far wing) up."""
    scale = min((MAP[0] - 60) / (length_m + 20), (MAP[1] - 60) / (width_m + 20))
    centre = np.array([MAP[0] / 2, MAP[1] / 2])
    return lambda xy: (centre + np.asarray(xy, dtype=float) * [scale, -scale]).astype(np.int32), scale


def _team_bgr(team_colours: dict | None, team: str | None):
    """BGR for a team's badge, or None (no teams shown, or the team is unknown)."""
    if team_colours is None or team is None:
        return None
    return team_colours.get(team)


def _badge(picture, corner: tuple[int, int], colour) -> None:
    """A small square in a team's badge colour."""
    import cv2

    if colour is not None:
        x, y = corner
        cv2.rectangle(picture, (x, y), (x + 12, y + 12), colour, -1)
        cv2.rectangle(picture, (x, y), (x + 12, y + 12), (255, 255, 255), 1)


def _draw_map(rows: list[dict], people: list[dict], map_trails: dict, lines, to_map, team_colours=None) -> np.ndarray:
    import cv2

    picture = np.full((MAP[1], MAP[0], 3), (40, 90, 45), np.uint8)
    for line in lines:
        cv2.polylines(picture, [to_map(line.points)], False, (235, 235, 235) if line.painted else (150, 170, 150), 2,
                      cv2.LINE_AA)
    for row in rows:  # each camera's own placement, faint, under the merged person
        if row["ground_x"] is None:
            continue
        x, y = to_map([row["ground_x"], row["ground_y"]])
        if row["role"] == "ball":
            cv2.drawMarker(picture, (int(x), int(y)), BALL, cv2.MARKER_STAR, 18, 2, cv2.LINE_AA)
            continue
        cv2.circle(picture, (int(x), int(y)), 3, CAMERA_COLOURS.get(row["angle"], (255, 255, 255)), -1, cv2.LINE_AA)
    for points in map_trails.values():
        if len(points) > 1:
            cv2.polylines(picture, [to_map(list(points))], False, (200, 200, 200), 1, cv2.LINE_AA)
    for person in people:
        x, y = to_map([person["x"], person["y"]])
        colour = _track_colour(person["track_id"])
        cv2.circle(picture, (int(x), int(y)), 9, colour, -1 if person["role"] == "player" else 3, cv2.LINE_AA)
        cv2.circle(picture, (int(x), int(y)), 9, (0, 0, 0), 1, cv2.LINE_AA)
        label = ("U" if person["role"] == "umpire" else "") + (str(person["track_id"]) if person["track_id"] else "?")
        cv2.putText(picture, label, (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        _badge(picture, (int(x) - 22, int(y) - 22), _team_bgr(team_colours, person.get("team")))
    legend = [("side", "side"), ("behind_left", "behind L goal"), ("behind_right", "behind R goal")]
    for i, (angle, text) in enumerate(legend):
        cv2.circle(picture, (30, 30 + 26 * i), 7, CAMERA_COLOURS[angle], -1, cv2.LINE_AA)
        cv2.putText(picture, text, (46, 36 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    for i, (team, colour) in enumerate((team_colours or {}).items()):
        _badge(picture, (MAP[0] - 260, 24 + 26 * i), colour)
        cv2.putText(picture, team, (MAP[0] - 240, 36 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picture, "big dot: a person on the ground (number = ground track id; ring = umpire)   small dots: each "
                "camera's placement   star: ball (on the ground only if it is)", (30, MAP[1] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return picture


def _draw_camera(image: np.ndarray, rows: list[dict], trails: dict, caption: str, team_colours=None) -> np.ndarray:
    import cv2

    picture = image.copy()
    for (angle_track, points) in trails.items():
        if len(points) > 1:
            cv2.polylines(picture, [np.array(points, np.int32)], False, _track_colour(angle_track[1]), 3, cv2.LINE_AA)
    for row in rows:
        x1, y1, x2, y2 = (int(v) for v in (row["x1"], row["y1"], row["x2"], row["y2"]))
        if row["role"] == "ball":
            cv2.circle(picture, ((x1 + x2) // 2, (y1 + y2) // 2), max(12, (x2 - x1)), BALL, 3, cv2.LINE_AA)
            continue
        ground_id = row.get("ground_id")
        colour = _track_colour(ground_id)
        cv2.rectangle(picture, (x1, y1), (x2, y2), colour, 3 if row["role"] == "player" else 2)
        label = ("U" if row["role"] == "umpire" else "") + (str(ground_id) if ground_id is not None else "?")
        cv2.putText(picture, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(picture, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2, cv2.LINE_AA)
        _badge(picture, (x2 + 3, y1), _team_bgr(team_colours, row.get("team")))
    tile = cv2.resize(picture, TILE, interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (TILE[0], 26), (0, 0, 0), -1)
    cv2.putText(tile, caption, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def render(con: duckdb.DuckDBPyConnection, match_id: int, window: dict, plan: dict, length_m: float, width_m: float,
           out_path: Path, fps: float, angles: tuple[str, ...], use_teams: bool = False) -> dict:
    """Write the review video for one window ({label, start_s, end_s}), at the tracking rate, in real time."""
    rows = objects_in_window(con, match_id, window["start_s"], window["end_s"])
    team_colours = _team_colours(rows) if any(row.get("team") for row in rows) else None
    people_by_moment = defaultdict(list)  # time to 0.01 s -> merged people on the ground
    for person in fuse(rows, use_teams=use_teams):
        people_by_moment[round(person["video_s"], 2)].append(person)
        for index in person["members"]:
            rows[index]["ground_id"] = person["track_id"]
    by_moment = defaultdict(list)  # (angle, time to 0.01 s) -> rows
    for row in rows:
        by_moment[(row["angle"], round(row["video_s"], 2))].append(row)
    map_trails = defaultdict(lambda: deque(maxlen=int(TRAIL_S * fps)))
    to_map, _ = _map_transform(length_m, width_m)
    lines = ground_lines(length_m, width_m)

    streams = []
    for angle in angles:
        video = plan["videos"][angle]
        offset = video["angle_offset_s"]
        streams.append((angle, offset, read_frames(Path(video["path"]), window["start_s"] + offset, window["end_s"] + offset,
                                                   fps, video["width"], video["height"])))
    trails = {angle: defaultdict(lambda: deque(maxlen=int(TRAIL_S * fps))) for angle in angles}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = TILE[0] * len(angles), TILE[1] + MAP[1]
    command = [find_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "23", str(out_path)]
    written = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for moments in zip(*(frames for _, _, frames in streams)):
            tiles, on_map = [], []
            for (angle, offset, _), (file_s, image) in zip(streams, moments):
                t = round(file_s - offset, 2)
                here = by_moment.get((angle, t), [])
                for row in here:
                    if row["role"] != "ball" and row.get("ground_id") is not None:
                        trails[angle][(angle, row["ground_id"])].append(((row["x1"] + row["x2"]) / 2, row["y2"]))
                on_map.extend(here)
                people = sum(row["role"] != "ball" for row in here)
                tiles.append(_draw_camera(image, here, trails[angle],
                                          f"{window['label']}  {angle}  {t - window['start_s']:.1f}s  {people} people",
                                          team_colours))
            people = people_by_moment.get(round(moments[0][0] - streams[0][1], 2), [])
            for person in people:
                if person["track_id"] is not None:
                    map_trails[person["track_id"]].append((person["x"], person["y"]))
            frame = np.vstack([np.hstack(tiles), _fit_width(_draw_map(on_map, people, map_trails, lines, to_map,
                                                                      team_colours), width)])
            encoder.stdin.write(frame.tobytes())
            written += 1
        encoder.stdin.close()
    return {"out": str(out_path), "frames": written, "objects": len(rows)}


def _team_colours(rows: list[dict]) -> dict:
    """Badge colour per stored team: the squads in name order, then umpires."""
    squads = sorted({row["team"] for row in rows if row.get("team") not in (None, UMPIRE)})
    colours = dict(zip(squads, TEAM_BADGES))
    colours[UMPIRE] = BALL
    return colours


def _fit_width(picture: np.ndarray, width: int) -> np.ndarray:
    """The map at the video's width (it is drawn 1920 wide; fewer cameras make a narrower video)."""
    import cv2

    if picture.shape[1] == width:
        return picture
    return cv2.resize(picture, (width, int(picture.shape[0] * width / picture.shape[1])), interpolation=cv2.INTER_AREA)
