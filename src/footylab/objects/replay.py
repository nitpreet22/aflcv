"""Animated chain replays: a possession chain's video beside a top-down board of every tracked player, with the
chain's transactions listed and the ball drawn where each one happened.

Layout (1920 x 1080, at the video's frame rate): the match video top left (VIDEO), the chain's transactions under
it (the current one lit), and on the right the whole ground standing up (the goals at the top and bottom), with
each fused player as a dot in their team's colour (the ground track's most common team, so a dot doesn't flicker),
umpires as small rings, and the ball's path through the chain's located transactions (objects.contests places
each on its likely carrier).

The board shows the stored fused players (`footylab objects fuse`), so a replay needs no tracking or GPU: it
reads the warehouse and the video. Positions are fusion's: about 42 people a moment for 36 players, and a person
can show twice for a moment or two in a pack.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

from footylab.ground.runner import read_frames
from footylab.keypoints.schema import ground_lines
from footylab.media import find_ffmpeg
from footylab.objects import contests

FRAME = (1920, 1080)
VIDEO = (1152, 648)
BOARD = (FRAME[0] - VIDEO[0], FRAME[1])
HOME_BGR, AWAY_BGR = (214, 120, 42), (52, 104, 235)      # blue and orange (the charts' first two series colours)
UMPIRE_BGR, BALL_BGR = (40, 220, 240), (60, 235, 255)
GRASS, GRASS_EDGE, PANEL = (48, 98, 52), (38, 78, 42), (24, 26, 24)


def chain_info(con: duckdb.DuckDBPyConnection, match_id: int, chain_id: int) -> dict:
    """The chain's quarter, clock span, team, opponent, outcome and final transaction id."""
    row = con.execute("SELECT period, start_secs, end_secs, team, opponent, outcome, final_trx_id, points FROM chains "
                      "WHERE match_id = ? AND chain_id = ?", [match_id, chain_id]).fetchone()
    if row is None:
        raise ValueError(f"No chain {match_id}:{chain_id}; find chains with `footylab search chains`.")
    keys = ("period", "start_secs", "end_secs", "team", "opponent", "outcome", "final_trx_id", "points")
    return dict(zip(keys, row))


def chain_transactions(con: duckdb.DuckDBPyConnection, match_id: int, chain: dict, offset_s: float) -> list[dict]:
    """The chain's transactions in order: match video time, clock, team, player, code and its name."""
    rows = con.execute(
        """SELECT e.match_trx_id, e.period_secs, e.squad_name, e.fullname, e.statistic_code, coalesce(s.name, e.statistic_code)
           FROM events e LEFT JOIN stat_codes s ON s.code = e.statistic_code
           WHERE e.match_id = ? AND e.final_trx_id = ? ORDER BY e.period_secs, e.match_trx_id""",
        [match_id, chain["final_trx_id"]]).fetchall()
    return [{"trx_id": trx, "video_s": offset_s + secs, "clock_s": secs, "team": team, "player": player or "",
             "code": code, "name": name} for trx, secs, team, player, code, name in rows]


def board_people(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> dict:
    """{moment (0.1 s): [(x, y, role, team)]}: confirmed people, each with their ground track's most common team."""
    rows = con.execute(
        """WITH placed AS (SELECT video_s, track_id, role, team, x, y FROM ground_players
                           WHERE match_id = ? AND video_s BETWEEN ? AND ? AND track_id IS NOT NULL),
                track_team AS (SELECT track_id, mode(team) AS team FROM placed WHERE team IS NOT NULL GROUP BY track_id)
           SELECT round(p.video_s, 1), p.x, p.y, p.role, k.team FROM placed p LEFT JOIN track_team k USING (track_id)""",
        [match_id, start_s, end_s]).fetchall()
    people = defaultdict(list)
    for t, x, y, role, team in rows:
        people[float(t)].append((x, y, role, team))
    return people


def board_transform(length_m: float, width_m: float):
    """Ground metres -> board pixels, standing up: +x (goal to goal) up the board, +y to the right."""
    scale = min((BOARD[1] - 90) / (length_m + 12), (BOARD[0] - 40) / (width_m + 12))
    centre = np.array([BOARD[0] / 2, BOARD[1] / 2 + 20])

    def to_board(points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return (centre + np.column_stack([points[:, 1], -points[:, 0]]) * scale).astype(np.int32)
    return to_board, scale


def draw_ground(length_m: float, width_m: float, to_board, scale: float) -> np.ndarray:
    import cv2

    board = np.full((BOARD[1], BOARD[0], 3), PANEL, np.uint8)
    centre = tuple(int(v) for v in to_board([0.0, 0.0])[0])
    axes = (int(width_m / 2 * scale), int(length_m / 2 * scale))
    cv2.ellipse(board, centre, axes, 0, 0, 360, GRASS, -1, cv2.LINE_AA)
    cv2.ellipse(board, centre, axes, 0, 0, 360, GRASS_EDGE, 3, cv2.LINE_AA)
    for line in ground_lines(length_m, width_m):
        if line.painted:
            cv2.polylines(board, [to_board(line.points)], False, (215, 225, 215), 2, cv2.LINE_AA)
    return board


def draw_text(picture: np.ndarray, items: list[tuple]) -> np.ndarray:
    """Draw (x, y, text, size, BGR) items with Pillow's scalable font (no system fonts needed)."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(picture[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    fonts = {}
    for x, y, text, size, bgr in items:
        font = fonts.setdefault(size, ImageFont.load_default(size=size))
        draw.text((x, y), text, font=font, fill=(bgr[2], bgr[1], bgr[0]))
    return np.asarray(image)[:, :, ::-1].copy()


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def render(con: duckdb.DuckDBPyConnection, match_id: int, chain_id: int, video: dict, length_m: float, width_m: float,
           out_path: Path, before_s: float = 3.0, after_s: float = 3.0, fps: float = 25.0) -> dict:
    """Write one chain's replay to out_path (see the module doc). video: {path, angle_offset_s, width, height}."""
    import cv2

    offsets = dict(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    chain = chain_info(con, match_id, chain_id)
    offset = offsets[chain["period"]]
    start_s, end_s = offset + chain["start_secs"] - before_s, offset + chain["end_secs"] + after_s
    transactions = chain_transactions(con, match_id, chain, offset)
    home, away = con.execute("SELECT home_squad, away_squad FROM matches WHERE match_id = ?", [match_id]).fetchone()
    colour = {home: HOME_BGR, away: AWAY_BGR}
    ball_at = {row["trx_id"]: (row["ball_x"], row["ball_y"]) for row in contests.contests(con, match_id, start_s, end_s)}
    path = [(t["video_s"], ball_at[t["trx_id"]]) for t in transactions if t["trx_id"] in ball_at]
    people = board_people(con, match_id, start_s - 0.5, end_s + 0.5)
    to_board, scale = board_transform(length_m, width_m)
    ground = draw_text(draw_ground(length_m, width_m, to_board, scale), [
        (20, 16, home, 24, HOME_BGR), (20, 46, away, 24, AWAY_BGR),
        (20, BOARD[1] - 40, "dots: players placed by tracking  ·  yellow: the ball's path", 18, (200, 205, 200))])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [find_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{FRAME[0]}x{FRAME[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "22", "-movflags", "+faststart", str(out_path)]
    frames = read_frames(Path(video["path"]), start_s + video["angle_offset_s"], end_s + video["angle_offset_s"], fps,
                         video["width"], video["height"])
    header = (f"Q{chain['period']} {_clock(chain['start_secs'])}  {chain['team']} chain  ·  ended: "
              f"{chain['outcome']}" + (f" ({chain['points']} points)" if chain["points"] else ""))
    def log_panel(current: int) -> np.ndarray:
        """The transaction log under the video, with the current transaction lit (drawn once per transaction)."""
        panel = np.full((FRAME[1] - VIDEO[1], VIDEO[0], 3), PANEL, np.uint8)
        items = [(24, 18, header, 30, (240, 240, 240))]
        first = max(0, min(current - 4, len(transactions) - 8))
        for row, i in enumerate(range(first, min(first + 8, len(transactions)))):
            tr = transactions[i]
            y = 70 + 42 * row
            cv2.rectangle(panel, (24, y + 8), (40, y + 24), colour.get(tr["team"], (150, 150, 150)), -1)
            shade = (245, 245, 245) if i == current else (150, 155, 150)
            items.append((52, y, f"{_clock(tr['clock_s'])}  {tr['player']}  ·  {tr['name']}", 26, shade))
        return draw_text(panel, items)

    panels: dict[int, np.ndarray] = {}
    written = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for file_s, image in frames:
            t = file_s - video["angle_offset_s"]
            frame = np.full((FRAME[1], FRAME[0], 3), PANEL, np.uint8)
            frame[:VIDEO[1], :VIDEO[0]] = cv2.resize(image, VIDEO, interpolation=cv2.INTER_AREA)
            board = ground.copy()
            for x, y, role, team in people.get(round(t, 1), []):
                (px, py), = to_board([x, y])
                if role == "umpire":
                    cv2.circle(board, (int(px), int(py)), 5, UMPIRE_BGR, 2, cv2.LINE_AA)
                else:
                    cv2.circle(board, (int(px), int(py)), 8, colour.get(team, (150, 150, 150)), -1, cv2.LINE_AA)
                    cv2.circle(board, (int(px), int(py)), 8, (245, 245, 245), 1, cv2.LINE_AA)
            done = [xy for when, xy in path if when <= t]
            if len(done) > 1:
                cv2.polylines(board, [to_board(done)], False, BALL_BGR, 2, cv2.LINE_AA)
            if done:
                (bx, by), = to_board([done[-1]])
                cv2.circle(board, (int(bx), int(by)), 12, BALL_BGR, 2, cv2.LINE_AA)
            frame[:, VIDEO[0]:] = board
            current = max((i for i, tr in enumerate(transactions) if tr["video_s"] <= t), default=-1)
            if current not in panels:
                panels[current] = log_panel(current)
            frame[VIDEO[1]:, :VIDEO[0]] = panels[current]
            encoder.stdin.write(frame.tobytes())
            written += 1
        encoder.stdin.close()
    return {"chain": f"{match_id}:{chain_id}", "out": str(out_path), "frames": written, "seconds": round(written / fps, 1),
            "transactions": len(transactions), "located": len(path), "outcome": chain["outcome"]}
