"""Highlight clips: find the moments, cut them from each camera angle, and write a manifest.

A moment is a transaction event (e.g. Max Gawn's hitouts) placed on the match video with the
quarter offsets from `footylab sync fit`. Each moment becomes a window from `before_s` before to
`after_s` after it; windows that overlap or nearly touch are merged into one clip. Clips are
re-encoded (H.264, frame-accurate cuts) either per angle or as a 2x2 grid of all angles.

Output: <out_dir>/<match_id>/<name>/ holding the clips, optional reels, and manifest.json. Files
that already exist are kept unless `force` is set, so re-running only fills gaps.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb

from footylab.media import escape_drawtext, find_label_font, run_ffmpeg
from footylab.search import parse_chain_ref
from footylab.stats import resolve_stats
from footylab.sync import period_offsets
from footylab.videos import ANGLES, match_videos
from footylab.warehouse import MissingDataError, require_tables

# Each angle is a 960x540 tile, filled row by row: 2 angles sit side by side (1920x540),
# 3 or 4 make a 2x2 grid (1920x1080, the fourth tile black when there are 3).
GRID_TILE = (960, 540)
GRID_POSITIONS = ["0_0", "960_0", "0_540", "960_540"]


@dataclass
class ClipRequest:
    match_id: int
    chains: list[str] = field(default_factory=list)  # chain references "<match_id>:<chain_id>" (from search)
    stats: list[str] = field(default_factory=list)  # stat names, e.g. ["hitouts"]
    codes: list[str] = field(default_factory=list)  # raw statistic codes, e.g. ["CBCL"]
    player: str | None = None  # case-insensitive part of a name, or a person_id
    team: str | None = None  # exact squad_name; resolve user text with catalog.resolve_team
    periods: list[int] = field(default_factory=list)
    before_s: float = 4.0
    after_s: float = 6.0
    merge_gap_s: float = 1.0
    angles: list[str] = field(default_factory=list)  # default: every registered angle
    layout: str = "single"  # "single": one file per angle; "grid": all angles in one 2x2 file
    reel: bool = False  # also join the clips into one reel per angle (or one grid reel)
    limit: int | None = None
    name: str | None = None
    out_dir: Path = Path("outputs/clips")
    label: bool = True
    force: bool = False
    dry_run: bool = False


@dataclass
class Moment:
    match_trx_id: int
    period: int
    period_secs: int
    video_s: float
    code: str
    player: str | None
    team: str | None  # every squad with a row in the event, e.g. "Melbourne/GWS GIANTS" for a centre bounce
    end_video_s: float | None = None  # set for chains, which last from video_s to end_video_s


@dataclass
class Clip:
    index: int
    start_s: float  # match video seconds
    end_s: float
    moments: list[Moment]
    files: dict[str, str] = field(default_factory=dict)  # angle (or "grid") -> path


def _moment_condition(request: ClipRequest) -> tuple[str, list]:
    """SQL for the events to clip: the union of the requested stats and raw codes."""
    alternatives = []
    for stat in resolve_stats(request.stats) if request.stats else []:
        codes = ", ".join(f"'{code}'" for code in stat.codes)
        zone = f" AND e.zone_logical_afl = '{stat.zone_logical}'" if stat.zone_logical else ""
        alternatives.append(f"(e.statistic_code IN ({codes}){zone})")
    parameters: list = []
    if request.codes:
        alternatives.append(f"e.statistic_code IN ({', '.join('?' for _ in request.codes)})")
        parameters += request.codes
    if not alternatives:
        raise ValueError("Say what to clip with --stats (see `footylab stats list`) and/or --codes")
    return "(" + " OR ".join(alternatives) + ")", parameters


def find_chain_moments(con: duckdb.DuckDBPyConnection, request: ClipRequest, offsets: dict[int, float]) -> list[Moment]:
    """One moment per referenced chain, from its first to its last event."""
    require_tables(con, "chains")
    moments = []
    for ref in request.chains:
        match_id, chain_id = parse_chain_ref(ref)
        if match_id != request.match_id:
            raise ValueError(f"Chain {ref} is from match {match_id}, not --match {request.match_id}")
        row = con.execute(
            "SELECT period, start_secs, end_secs, initial_state, outcome, scorer, team FROM chains "
            "WHERE match_id = ? AND chain_id = ?",
            [match_id, chain_id],
        ).fetchone()
        if row is None:
            raise MissingDataError(f"No chain {ref}; find chains with `footylab search chains`.")
        period, start_secs, end_secs, initial_state, outcome, scorer, team = row
        if period in offsets:
            moments.append(Moment(chain_id, period, start_secs, start_secs + offsets[period],
                                  f"{initial_state}->{outcome}", scorer, team, end_video_s=end_secs + offsets[period]))
    return sorted(moments, key=lambda moment: moment.video_s)


def find_moments(con: duckdb.DuckDBPyConnection, request: ClipRequest) -> list[Moment]:
    require_tables(con, "events")
    offsets = period_offsets(con, request.match_id)
    if request.chains:
        if request.stats or request.codes:
            raise ValueError("Give either --chains or --stats/--codes, not both")
        return find_chain_moments(con, request, offsets)
    condition, parameters = _moment_condition(request)
    filters = ["e.match_id = ?", condition]
    parameters = [request.match_id, *parameters]
    if request.player:
        if request.player.isdigit():
            filters.append("e.person_id = ?")
            parameters.append(int(request.player))
        else:
            filters.append("e.fullname ILIKE ?")
            parameters.append(f"%{request.player}%")
    if request.team:
        filters.append("e.squad_name = ?")
        parameters.append(request.team)
    if request.periods:
        filters.append(f"e.period IN ({', '.join('?' for _ in request.periods)})")
        parameters += request.periods
    rows = con.execute(
        f"""
        SELECT match_trx_id, any_value(period), any_value(period_secs), string_agg(DISTINCT statistic_code, '+'),
               any_value(fullname), string_agg(DISTINCT squad_name, '/')
        FROM events AS e WHERE {' AND '.join(filters)}
        GROUP BY match_trx_id ORDER BY any_value(period), any_value(period_secs), match_trx_id
        """,
        parameters,
    ).fetchall()
    moments = []
    for trx, period, period_secs, code, player, team in rows:
        if period in offsets:  # quarters without an offset can't be placed on the video
            moments.append(Moment(trx, period, period_secs, period_secs + offsets[period], code, player, team))
    return moments


def plan_clips(moments: list[Moment], request: ClipRequest, video_duration_s: float) -> list[Clip]:
    """Turn moments into windows, merging windows that overlap or are within merge_gap_s."""
    clips: list[Clip] = []
    for moment in moments:
        start = max(0.0, moment.video_s - request.before_s)
        last = moment.end_video_s if moment.end_video_s is not None else moment.video_s
        end = min(video_duration_s, last + request.after_s)
        if clips and start <= clips[-1].end_s + request.merge_gap_s:
            clips[-1].end_s = max(clips[-1].end_s, end)
            clips[-1].moments.append(moment)
        else:
            clips.append(Clip(index=len(clips) + 1, start_s=start, end_s=end, moments=[moment]))
    return clips[: request.limit] if request.limit else clips


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def default_name(request: ClipRequest) -> str:
    if request.chains:
        first = request.chains[0].split(":")[-1]
        return _slug(f"chains-{first}-{len(request.chains)}")
    who = request.player or request.team or "all"
    what = "-".join(request.stats + request.codes)
    return _slug(f"{who}-{what}")


def _clock(period_secs: int) -> str:
    return f"{period_secs // 60:02d}:{period_secs % 60:02d}"


def _label(clip: Clip) -> str:
    first = clip.moments[0]
    who = f"  {first.player}" if first.player else ""
    if first.end_video_s is not None:  # a chain: say whose it was
        who = f"  {first.team}" + (f" ({first.player})" if first.player else "")
    more = f"  (+{len(clip.moments) - 1} more)" if len(clip.moments) > 1 else ""
    return f"Q{first.period} {_clock(first.period_secs)}{who}  {first.code}{more}"


def _clip_stem(clip: Clip) -> str:
    first = clip.moments[0]
    return f"{clip.index:03d}_q{first.period}_{first.period_secs // 60:02d}m{first.period_secs % 60:02d}s"


def _drawtext(text: str, font: str | None, size: int, y: str = "h-text_h-24") -> str | None:
    """A boxed white label, bottom-left by default (club feeds put their own overlays top-left).

    None when no font is available.
    """
    if font is None:
        return None
    return (
        f"drawtext=fontfile='{font}':text='{escape_drawtext(text)}':x=24:y={y}:fontsize={size}:"
        "fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=10"
    )


def _encode_single(clip: Clip, video: dict, out_path: Path, label: str | None, font: str | None) -> None:
    start = clip.start_s + video["angle_offset_s"]
    filters = [f for f in [_drawtext(label, font, 40) if label else None] if f]
    arguments = ["-ss", f"{start:.3f}", "-i", video["path"], "-t", f"{clip.end_s - clip.start_s:.3f}"]
    if filters:
        arguments += ["-vf", ",".join(filters)]
    arguments += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]
    arguments += ["-c:a", "aac"] if video["has_audio"] else ["-an"]
    run_ffmpeg([*arguments, "-movflags", "+faststart", str(out_path)])


def _encode_grid(clip: Clip, videos: list[dict], out_path: Path, label: str | None, font: str | None) -> None:
    arguments: list[str] = []
    for video in videos:
        start = clip.start_s + video["angle_offset_s"]
        arguments += ["-ss", f"{start:.3f}", "-t", f"{clip.end_s - clip.start_s:.3f}", "-i", video["path"]]
    width, height = GRID_TILE
    tiles = []
    for i, video in enumerate(videos):
        tile = f"[{i}:v]scale={width}:{height},setsar=1"
        angle_label = _drawtext(video["angle"].replace("_", " "), font, 26, y="h-text_h-16")
        tiles.append(f"{tile},{angle_label}[t{i}]" if angle_label else f"{tile}[t{i}]")
    layout = "|".join(GRID_POSITIONS[: len(videos)])
    stacked = "".join(f"[t{i}]" for i in range(len(videos)))
    graph = ";".join(tiles) + f";{stacked}xstack=inputs={len(videos)}:layout={layout}:fill=black"
    # The clip label sits on the seam between the top and bottom rows of tiles.
    title = _drawtext(label, font, 34, y="(h-text_h)/2") if label else None
    graph += f",{title}[v]" if title else "[v]"
    arguments += ["-filter_complex", graph, "-map", "[v]", "-an"]
    arguments += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]
    run_ffmpeg([*arguments, "-movflags", "+faststart", str(out_path)])


def _join_reel(parts: list[Path], out_path: Path) -> None:
    listing = out_path.with_suffix(".txt")
    listing.write_text("".join(f"file '{part.resolve()}'\n" for part in parts))
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out_path)])
    listing.unlink()


# Settings that change what an existing clip file contains; reusing files cut with other values
# would silently mix clip windows or labels.
CLIP_CONTENT_SETTINGS = ("before_s", "after_s", "merge_gap_s", "label", "layout")


def _refuse_mismatched_reuse(out_dir: Path, request: ClipRequest) -> None:
    manifest = out_dir / "manifest.json"
    if request.force or request.dry_run or not manifest.exists():
        return
    previous = json.loads(manifest.read_text()).get("request", {})
    changed = [name for name in CLIP_CONTENT_SETTINGS if name in previous and previous[name] != getattr(request, name)]
    if changed:
        details = ", ".join(f"{name} {previous[name]} -> {getattr(request, name)}" for name in changed)
        raise ValueError(
            f"{out_dir} holds clips cut with other settings ({details}). "
            "Use --name for a new folder, or --force to re-encode."
        )


def make_clips(con: duckdb.DuckDBPyConnection, request: ClipRequest) -> dict:
    """Plan and (unless dry_run) encode the clips; returns a summary that is also written as manifest.json."""
    if request.layout not in ("single", "grid"):
        raise ValueError("--layout must be 'single' or 'grid'")
    registered = match_videos(con, request.match_id)
    unknown = [angle for angle in request.angles if angle not in ANGLES]
    if unknown:
        raise ValueError(f"Unknown angle(s) {', '.join(unknown)}. Valid: {', '.join(ANGLES)}")
    angles = [angle for angle in (request.angles or list(registered)) if angle in registered]
    if not angles:
        raise ValueError(f"None of the requested angles is registered; registered: {', '.join(registered)}")
    videos = [registered[angle] for angle in angles]

    moments = find_moments(con, request)
    clips = plan_clips(moments, request, min(video["duration_s"] for video in videos))
    out_dir = request.out_dir / str(request.match_id) / (request.name or default_name(request))
    _refuse_mismatched_reuse(out_dir, request)
    font = find_label_font() if request.label else None
    encoded, kept = 0, 0

    if not request.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        label = _label(clip) if request.label else None
        targets = {"grid": out_dir / f"{_clip_stem(clip)}_grid.mp4"} if request.layout == "grid" else {
            angle: out_dir / f"{_clip_stem(clip)}_{angle}.mp4" for angle in angles
        }
        for key, path in targets.items():
            clip.files[key] = str(path)
            if request.dry_run:
                continue
            if path.exists() and not request.force:
                kept += 1
                continue
            if key == "grid":
                _encode_grid(clip, videos, path, label, font)
            else:
                _encode_single(clip, registered[key], path, label, font)
            encoded += 1

    reels = {}
    if request.reel and clips:
        for key in clips[0].files:
            reel_path = out_dir / f"reel_{key}.mp4"
            if not request.dry_run:
                _join_reel([Path(clip.files[key]) for clip in clips], reel_path)
            reels[key] = str(reel_path)

    summary = {
        "match_id": request.match_id,
        "output_dir": str(out_dir),
        "dry_run": request.dry_run,
        "moments": len(moments),
        "clips": len(clips),
        "files_encoded": encoded,
        "files_kept": kept,
        "labels": bool(font),
        "reels": reels,
        "clip_list": [
            {
                "index": clip.index,
                "start_s": round(clip.start_s, 2),
                "end_s": round(clip.end_s, 2),
                "label": _label(clip),
                "moments": [asdict(moment) for moment in clip.moments],
                "files": clip.files,
            }
            for clip in clips
        ],
    }
    if not request.dry_run:
        request_record = {**asdict(request), "out_dir": str(request.out_dir)}
        (out_dir / "manifest.json").write_text(json.dumps({"request": request_record, **summary}, indent=2))
    return summary
