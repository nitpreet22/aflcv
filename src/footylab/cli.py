"""The `footylab` command line.

Every command accepts --json (machine-readable result on stdout) and --db (database file; default
$FOOTYLAB_DB or warehouse/footylab.duckdb). Exit codes:

  0  success (including an empty result)
  1  unexpected error
  2  bad usage: unknown option or value; the message lists the valid ones
  3  missing data: a file, the database or a table isn't there yet; the message says what to run
  4  `footylab data verify` found a failing check
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from footylab import __version__, catalog, checks, clips, derive, search, stats, sync, videos
from footylab.ingest.sportscode import load_tags
from footylab.ingest.stat_codes import load_stat_codes
from footylab.ingest.transactions import load_transactions
from footylab.keypoints import dataset as keypoint_dataset
from footylab.keypoints import external as keypoint_external
from footylab.keypoints import frames as keypoint_frames
from footylab.keypoints.schema import schema_document
from footylab.models import MODELS, get_model, training
from footylab.models.spec import DataFilter
from footylab.output import emit, message
from footylab.warehouse import MissingDataError, connect, resolve_db_path

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_MISSING_DATA = 3
EXIT_CHECK_FAILED = 4

EXAMPLES = """\
examples:
  footylab data load-transactions "assets/AFL Club TRX 2025.csv"
  footylab data load-codes --xlsx "assets/Statistic Code Explanations.xlsx" --json-file assets/transactionMetadata.json
  footylab data load-tags "assets/Centre Bounces.xml" --match 166431312
  footylab data verify
  footylab data schema --table events --json
  footylab matches list --team Melbourne --round 1
  footylab stats list
  footylab stats player --match 166431312 --stats hitouts,clearances --sort hitouts --limit 5
  footylab stats player --season 2025 --player "Max Gawn" --json
  footylab stats team --season 2025 --stats inside_50s,clearances --json
  footylab video add --match 166431312 --angle broadcast "assets/Angle 1.mov"
  footylab sync fit --match 166431312
  footylab clips make --match 166431312 --player "Max Gawn" --stats hitouts --reel
  footylab clips make --match 166431312 --codes CEBO --layout grid --before 1 --after 3   # check the sync by eye
  footylab search chains --match 166431312 --team Melbourne --start cb --hitout-won --inside-50-within 3
  footylab search text "intercept mark defensive 50" --match 166431312
  footylab search similar 166431312:6300 --season 2025 --k 5
  footylab clips make --match 166431312 --chains 166431312:100,166431312:6300 --before 2 --after 3
  footylab models train xscore --season 2025
  footylab models predict xscore --match 166431312 --by player --limit 10
  footylab keypoints schema --match 166431312
  footylab keypoints frames --match 166431312 --per-angle 25 --out outputs/keypoints/frames
  footylab keypoints export outputs/keypoints/frames outputs/keypoints/labels.json --out outputs/keypoints/dataset
  footylab keypoints import outputs/roboflow/aeyron__afl-keypoint-detection__v2 --scheme afl-keypoint-detection --source aeyron --angle broadcast --original-size 1920x1080 --out outputs/keypoints/external/aeyron
  footylab keypoints export outputs/keypoints/frames outputs/keypoints/labels.json --extra outputs/keypoints/external/aeyron --out outputs/keypoints/dataset
  footylab ground calibrate --match 166431312 --checkpoint outputs/keypoints/runs/<run>/checkpoint_best_ema.pth --period 1 --start 5:00 --end 7:00
  footylab ground project --match 166431312 --angle behind_left --period 1 --clock 6:00 --pixel 960,700
  footylab ground overlay --match 166431312 --period 1 --start 5:00 --end 6:00 --out outputs/ground/q1-5m.mp4
  footylab ground calibrate --match 166431312 --checkpoint <run>/checkpoint_best_ema.pth --centre-bounces
  footylab ground clip --match 166431312 --checkpoint <run>/checkpoint_best_ema.pth --bounce 12 --out-dir outputs/ground/clips
  footylab objects track --match 166431312 --checkpoint <detector>.pth --bounce 12
  footylab objects review --match 166431312 --bounce 12 --out-dir outputs/objects
"""


# Command handlers: each takes the parsed arguments and returns (result, exit code).


def cmd_load_transactions(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=False) as con:
        message(f"Loading {args.csv} into {args.db_path} ...")
        counts = load_transactions(con, Path(args.csv))
        counts.update(derive.build_derived_tables(con))
        return counts, EXIT_OK


def cmd_load_codes(args: argparse.Namespace) -> tuple[object, int]:
    xlsx = Path(args.xlsx) if args.xlsx else None
    json_file = Path(args.json_file) if args.json_file else None
    with connect(args.db_path, read_only=False) as con:
        return load_stat_codes(con, xlsx_path=xlsx, json_path=json_file), EXIT_OK


def cmd_load_tags(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=False) as con:
        return [load_tags(con, Path(path), match_id=args.match) for path in args.xml], EXIT_OK


def cmd_status(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return catalog.table_status(con), EXIT_OK


def cmd_schema(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return catalog.describe_tables(con, only=args.table), EXIT_OK


def cmd_verify(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        results = checks.run_checks(con)
    failed = any(result["passed"] is False for result in results)
    return results, EXIT_CHECK_FAILED if failed else EXIT_OK


def cmd_matches_list(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return catalog.list_matches(con, team=args.team, season=args.season, round_number=args.round), EXIT_OK


def _event_filter(con, args: argparse.Namespace) -> stats.EventFilter:
    return stats.EventFilter(
        match_id=args.match, season=args.season, round_number=args.round,
        team=catalog.resolve_team(con, args.team) if args.team else None, player=getattr(args, "player", None),
    )


def _stat_names(args: argparse.Namespace) -> list[str] | None:
    return [name.strip() for name in args.stats.split(",")] if args.stats else None


def cmd_stats_list(args: argparse.Namespace) -> tuple[object, int]:
    return stats.stat_catalogue(), EXIT_OK


def cmd_stats_player(args: argparse.Namespace) -> tuple[object, int]:
    chosen = stats.resolve_stats(_stat_names(args))
    with connect(args.db_path, read_only=True) as con:
        rows = stats.player_stats(
            con, _event_filter(con, args), chosen, per_match=args.per_match and not args.per_game,
            per_game=args.per_game, sort_by=args.sort, limit=args.limit,
        )
    return rows, EXIT_OK


def cmd_stats_team(args: argparse.Namespace) -> tuple[object, int]:
    chosen = stats.resolve_stats(_stat_names(args))
    with connect(args.db_path, read_only=True) as con:
        rows = stats.team_stats(
            con, _event_filter(con, args), chosen, per_match=args.per_match and not args.per_game, per_game=args.per_game
        )
        return rows, EXIT_OK


def cmd_video_add(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=False) as con:
        video = videos.add_video(con, match_id=args.match, angle=args.angle, path=Path(args.path),
                                 angle_offset_s=args.angle_offset)
        return video, EXIT_OK


def cmd_video_list(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return videos.list_videos(con, args.match), EXIT_OK


def cmd_sync_fit(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=False) as con:
        fits = sync.fit_match(con, args.match, tag_code=args.tag_code, tolerance_s=args.tolerance)
        sync.save_fits(con, args.match, fits, method=f"tags:{args.tag_code}")
    rows = [vars(fit) for fit in fits]
    unsynced = [fit.period for fit in fits if fit.offset_s is None]
    if unsynced:
        message(f"warning: no offset for quarter(s) {unsynced}: too few anchors matched")
    return rows, EXIT_CHECK_FAILED if unsynced else EXIT_OK


def cmd_sync_show(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        offsets = sync.period_offsets(con, args.match)
    return [{"period": period, "offset_s": offset} for period, offset in sorted(offsets.items())], EXIT_OK


def _split(value: str | None) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()] if value else []


def cmd_clips_make(args: argparse.Namespace) -> tuple[object, int]:
    request = clips.ClipRequest(
        match_id=args.match, chains=_split(args.chains), stats=_split(args.stats), codes=_split(args.codes), player=args.player,
        team=args.team, periods=[int(p) for p in _split(args.periods)], before_s=args.before, after_s=args.after,
        merge_gap_s=args.merge_gap, angles=_split(args.angles), layout=args.layout, reel=args.reel,
        limit=args.limit, name=args.name, out_dir=Path(args.out_dir), label=not args.no_label,
        force=args.force, dry_run=args.dry_run,
    )
    with connect(args.db_path, read_only=True) as con:
        if request.team:
            request.team = catalog.resolve_team(con, request.team)
        if not args.dry_run:
            message("Encoding clips with ffmpeg; this takes a few seconds per clip and angle ...")
        return clips.make_clips(con, request), EXIT_OK


def cmd_models_list(args: argparse.Namespace) -> tuple[object, int]:
    rows = []
    for spec in MODELS.values():
        card_path = Path(args.model_dir) / spec.name / "card.json"
        rows.append({"model": spec.name, "unit": spec.unit, "classes": ",".join(spec.classes),
                     "trained": card_path.exists(), "description": spec.description})
    return rows, EXIT_OK


def cmd_models_train(args: argparse.Namespace) -> tuple[object, int]:
    spec = get_model(args.model)
    with connect(args.db_path, read_only=True) as con:
        message(f"Training {spec.name} with {args.folds}-fold cross-validation grouped by match ...")
        card = training.train(con, spec, DataFilter(season=args.season), folds=args.folds,
                              model_dir=Path(args.model_dir))
    return card, EXIT_OK


def cmd_models_card(args: argparse.Namespace) -> tuple[object, int]:
    return training.load_card(get_model(args.model), Path(args.model_dir)), EXIT_OK


PREDICTION_GROUPS = {"player": ["person_id", "player", "team"], "team": ["team"], "match": ["match_id"],
                     "row": None}


def cmd_models_predict(args: argparse.Namespace) -> tuple[object, int]:
    spec = get_model(args.model)
    if args.match is None and args.season is None:
        raise ValueError("Give --match or --season")
    with connect(args.db_path, read_only=False) as con:
        scored = training.predict(con, spec, DataFilter(match_id=args.match, season=args.season),
                                  model_dir=Path(args.model_dir))
    message(f"Stored {len(scored)} {spec.unit} predictions in predictions_{spec.name}")
    if scored.empty:
        return [], EXIT_OK
    group = PREDICTION_GROUPS[args.by]
    if group is not None:
        return training.summarise_by(scored, spec, group, args.limit), EXIT_OK
    rows = scored.sort_values(spec.value_name, ascending=False).round(3)
    if args.limit:
        rows = rows.head(args.limit)
    return rows.to_dict(orient="records"), EXIT_OK


def _chain_filter(con, args: argparse.Namespace) -> search.ChainFilter:
    def yes_no(value: str | None) -> bool | None:
        return None if value is None else value == "yes"

    return search.ChainFilter(
        match_id=args.match, season=args.season, round_number=args.round,
        team=catalog.resolve_team(con, args.team) if args.team else None,
        periods=[int(p) for p in _split(args.periods)], starts=_split(args.start), outcomes=_split(args.outcome),
        start_zones=_split(args.start_zone), end_zones=_split(args.end_zone),
        hitout_won=True if args.hitout_won else None, reached_inside_50=yes_no(args.reached_inside_50),
        inside_50_within=args.inside_50_within, min_disposals=args.min_disposals, max_disposals=args.max_disposals,
        min_pressured=args.min_pressured, involving=args.involving, where=args.where,
    )


def cmd_search_chains(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return search.find_chains(con, _chain_filter(con, args), limit=args.limit), EXIT_OK


def cmd_search_index(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=False) as con:
        message("Describing every chain and building the full-text index ...")
        return search.build_text_index(con), EXIT_OK


def cmd_search_text(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return search.text_search(con, args.query, _chain_filter(con, args), k=args.k), EXIT_OK


def cmd_search_similar(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        return search.similar_chains(con, args.chain, _chain_filter(con, args), k=args.k), EXIT_OK


def _add_chain_filter_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--match", type=int)
    command.add_argument("--season", type=int)
    command.add_argument("--round", type=int)
    command.add_argument("--team", help="team in possession: a name as exported, or a part of exactly one")
    command.add_argument("--periods", help="quarters, e.g. 1,2")
    command.add_argument("--start", help=f"how the chain started: {','.join(search.INITIAL_STATES)} (comma-separated)")
    command.add_argument("--outcome", help=f"how it ended: {','.join(search.OUTCOMES)} (score = goal or behind)")
    command.add_argument("--start-zone", help=f"zone it started in: {','.join(search.ZONES)}")
    command.add_argument("--end-zone", help=f"zone it ended in: {','.join(search.ZONES)}")
    command.add_argument("--hitout-won", action="store_true", help="the team in possession won the hitout")
    command.add_argument("--reached-inside-50", choices=["yes", "no"])
    command.add_argument("--inside-50-within", type=int, metavar="N", help="went inside 50 within N disposals")
    command.add_argument("--min-disposals", type=int)
    command.add_argument("--max-disposals", type=int)
    command.add_argument("--min-pressured", type=int, metavar="N", help="at least N disposals under pressure")
    command.add_argument("--involving", help="part of a name of a player in the team in possession")
    command.add_argument("--where", help="extra SQL condition on chains (alias c) and matches (alias m)")


def _add_event_filter_options(command: argparse.ArgumentParser, *, with_player: bool) -> None:
    command.add_argument("--match", type=int, help="match_id (see `footylab matches list`)")
    command.add_argument("--season", type=int, help="every match in the export for that year (all rounds as exported)")
    command.add_argument("--round", type=int, help="round number as exported")
    command.add_argument("--team", help="team name as exported, or a part of exactly one, e.g. 'gws' for 'GWS GIANTS'")
    if with_player:
        command.add_argument("--player", help="case-insensitive part of a player name, or a person_id")
    command.add_argument(
        "--stats", help=f"comma-separated stat names (default: {','.join(stats.DEFAULT_STATS)}); see `footylab stats list`"
    )


def cmd_keypoints_schema(args: argparse.Namespace) -> tuple[object, int]:
    if args.match is not None:
        with connect(args.db_path, read_only=True) as con:
            venue, length, width = keypoint_frames.venue_dimensions(con, args.match)
    elif args.length and args.width:
        venue, length, width = None, args.length, args.width
    else:
        raise ValueError("Give --match (venue from the transactions) or both --length and --width in metres.")
    document = schema_document(length, width, venue)
    if args.out:
        Path(args.out).write_text(json.dumps(document, indent=1))
        message(f"Wrote {args.out}")
    if args.json:
        return document, EXIT_OK
    return [{"index": i, **{k: point[k] for k in ("name", "x", "y", "kind", "description")}}
            for i, point in enumerate(document["keypoints"])], EXIT_OK


def cmd_keypoints_frames(args: argparse.Namespace) -> tuple[object, int]:
    with connect(args.db_path, read_only=True) as con:
        summary = keypoint_frames.extract_frames(
            con, args.match, per_angle=args.per_angle, out_dir=Path(args.out), angles=_split(args.angles) or None,
            seed=args.seed,
        )
    return summary, EXIT_OK


def cmd_keypoints_import(args: argparse.Namespace) -> tuple[object, int]:
    venue, offsets = None, None
    if args.match is not None:  # frames named like ours keep that match's venue and quarter
        with connect(args.db_path, read_only=True) as con:
            _, length, width = keypoint_frames.venue_dimensions(con, args.match)
            venue, offsets = (length, width), sync.period_offsets(con, args.match)
    original_size = None
    if args.original_size:
        width_px, height_px = args.original_size.lower().split("x")
        original_size = (int(width_px), int(height_px))
    summary = keypoint_external.import_coco(Path(args.coco_dir), args.scheme, Path(args.out), source=args.source,
                                            venue=venue, offsets=offsets, original_size=original_size, angle=args.angle)
    if summary["held_back"]:
        message(f"warning: {len(summary['held_back'])} frame(s) held back; see held_back")
    return summary, EXIT_OK


def cmd_keypoints_export(args: argparse.Namespace) -> tuple[object, int]:
    periods = tuple(int(p) for p in _split(args.valid_periods))
    summary = keypoint_dataset.export_dataset(Path(args.frames_dir), Path(args.labels), Path(args.out), valid_periods=periods,
                                              extra_dirs=tuple(Path(folder) for folder in args.extra))
    if summary["to_review"]:
        message(f"warning: {len(summary['to_review'])} frame(s) to review; see to_review")
    return summary, EXIT_OK


def _clock_seconds(text: str) -> float:
    """Seconds from a match clock "M:SS" (or plain seconds)."""
    if ":" not in text:
        return float(text)
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + float(seconds)


def _match_video_s(con, match_id: int, period: int, clock: str) -> float:
    """Match video seconds for a quarter and match clock, through the saved sync offsets."""
    offsets = sync.period_offsets(con, match_id)
    if period not in offsets:
        raise ValueError(f"Quarter {period} has no sync offset; synced quarters: {sorted(offsets)}.")
    return _clock_seconds(clock) + offsets[period]


def _ground_windows(con, args) -> list[dict]:
    """The windows a command covers: one centre bounce, every centre bounce, or one quarter/start/end window."""
    from footylab.ground import runner

    if getattr(args, "bounce", None) is not None:
        bounces = runner.centre_bounce_windows(con, args.match, before_s=args.before, after_s=args.after)
        if not 1 <= args.bounce <= len(bounces):
            raise ValueError(f"--bounce must be 1-{len(bounces)}: this match has {len(bounces)} centre bounces.")
        return [bounces[args.bounce - 1]]
    if args.centre_bounces:
        return runner.centre_bounce_windows(con, args.match, before_s=args.before, after_s=args.after)
    if args.period is None or args.start is None or args.end is None:
        raise ValueError("Give --centre-bounces, or --period with --start and --end.")
    start_s = _match_video_s(con, args.match, args.period, args.start)
    end_s = _match_video_s(con, args.match, args.period, args.end)
    if end_s <= start_s:
        raise ValueError("--end must be after --start.")
    return [{"label": "", "start_s": round(start_s, 2), "end_s": round(end_s, 2)}]


def cmd_ground_calibrate(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner
    from footylab.ground.model import load_model, predict_keypoints

    angles = tuple(_split(args.angles)) or runner.TRACK_ANGLES
    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        plan = runner.prepare(con, args.match, angles)
        if args.skip_done:  # carry on after an interrupted run
            windows = [window for window in windows
                       if not set(angles) <= runner.tracked_angles(con, args.match, window["start_s"], window["end_s"])]
    model = load_model(Path(args.checkpoint), device=args.device)
    totals = {angle: {"frames": 0, "fit": 0, "refined": 0, "interpolated": 0, "none": 0} for angle in angles}
    per_window = []
    for number, window in enumerate(windows, 1):
        row = {"window": window["label"] or f"{window['start_s']}-{window['end_s']} s"}
        for angle in angles:  # the database is open only to save, so other commands can run meanwhile
            times, track = runner.track_camera(plan, angle, window["start_s"], window["end_s"],
                                               lambda image: predict_keypoints(model, image), fps=args.fps)
            with connect(args.db_path, read_only=False) as con:
                summary = runner.save_track(con, args.match, angle, window["start_s"], window["end_s"], times, track)
            for key in totals[angle]:
                totals[angle][key] += summary[key]
            row[angle] = f"{summary['fit']}+{summary['interpolated']}/{summary['frames']}"
        per_window.append(row)
        message(f"{number}/{len(windows)} {row}")
    return {"match_id": args.match, "fps": args.fps, "windows": len(windows), "angles": totals,
            "per_window": per_window}, EXIT_OK


def cmd_ground_project(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner

    x, y = (float(value) for value in args.pixel.split(","))
    with connect(args.db_path, read_only=True) as con:
        video_s = _match_video_s(con, args.match, args.period, args.clock)
        homography, row = runner.ground_at(con, args.match, args.angle, video_s)
    if homography is None:
        return {**row, "angle": args.angle, "ground": None}, EXIT_OK
    ground_x, ground_y = runner.pixel_to_ground(homography, x, y)
    return {**row, "angle": args.angle, "pixel": [x, y], "x_m": ground_x, "y_m": ground_y}, EXIT_OK


def cmd_ground_overlay(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import overlay, runner

    with connect(args.db_path, read_only=True) as con:
        result = overlay.render(con, args.match, _ground_windows(con, args), Path(args.out), fps=args.fps,
                                angles=tuple(_split(args.angles)) or runner.TRACK_ANGLES)
    return result, EXIT_OK

def cmd_ground_clip(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import clip, runner
    from footylab.ground.model import load_model, predict_keypoints
    from footylab.keypoints.schema import ground_lines

    angles = tuple(_split(args.angles)) or videos.ANGLES
    with connect(args.db_path, read_only=True) as con:
        if args.bounce is not None:
            bounces = runner.centre_bounce_windows(con, args.match, before_s=args.before, after_s=args.after)
            if not 1 <= args.bounce <= len(bounces):
                raise ValueError(f"--bounce must be 1-{len(bounces)}: this match has {len(bounces)} centre bounces.")
            window, zero_s = bounces[args.bounce - 1], bounces[args.bounce - 1]["start_s"] + args.before
        elif args.period is not None and args.start and args.end:
            window = {"label": f"Q{args.period} {args.start}", "start_s": _match_video_s(con, args.match, args.period, args.start),
                      "end_s": _match_video_s(con, args.match, args.period, args.end)}
            zero_s = None
        else:
            raise ValueError("Give --bounce N, or --period with --start and --end.")
        plan = runner.prepare(con, args.match, angles)
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
    model = load_model(Path(args.checkpoint), device=args.device)
    lines = ground_lines(length_m, width_m)
    stem = window["label"].replace(" ", "_").replace(":", "m") or "window"
    clips = []
    for angle in angles:
        clips.append(clip.render_clip(plan["videos"][angle], angle, window["start_s"], window["end_s"],
                                      lambda image: predict_keypoints(model, image), plan["names"], plan["ground_xy"],
                                      lines, Path(args.out_dir) / f"{stem}-{angle}.mp4", fps=args.fps,
                                      label=window["label"], zero_s=zero_s))
        message(f"{angle}: {clips[-1]['out']}")
    return {"match_id": args.match, "window": window, "fps": args.fps, "clips": clips}, EXIT_OK


def cmd_objects_track(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner
    from footylab.objects import track
    from footylab.objects.detector import detect, load_detector

    angles = tuple(_split(args.angles)) or runner.TRACK_ANGLES
    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        plan = runner.prepare(con, args.match, angles)
        if args.skip_done and "object_tracks" in {row[0] for row in con.execute("SHOW TABLES").fetchall()}:
            windows = [w for w in windows if len({row[0] for row in con.execute(
                "SELECT DISTINCT angle FROM object_tracks WHERE match_id = ? AND video_s BETWEEN ? AND ?",
                [args.match, w["start_s"], w["end_s"]]).fetchall()}) < len(angles)]
        timelines = {(i, angle): track.load_timeline(con, args.match, angle, w["start_s"], w["end_s"],
                                                     plan["videos"][angle]["width"], plan["videos"][angle]["height"])
                     for i, w in enumerate(windows) for angle in angles}
    model = load_detector(Path(args.checkpoint), device=args.device)
    results = []
    for i, window in enumerate(windows):
        row = {"window": window["label"] or f"{window['start_s']}-{window['end_s']} s"}
        for angle in angles:
            video = plan["videos"][angle]
            frames = ((round(file_s - video["angle_offset_s"], 3), image) for file_s, image in runner.read_frames(
                Path(video["path"]), window["start_s"] + video["angle_offset_s"], window["end_s"] + video["angle_offset_s"],
                args.fps, video["width"], video["height"]))
            rows = track.track_camera(frames, lambda image: detect(model, image), timelines[(i, angle)], args.fps)
            with connect(args.db_path, read_only=False) as con:
                row[angle] = track.save_objects(con, args.match, angle, window["start_s"], window["end_s"], rows)
        results.append(row)
        message(f"{i + 1}/{len(windows)} {row['window']}: " + ", ".join(
            f"{angle} {row[angle]['players_per_frame']} players/frame, {row[angle]['tracks']} tracks" for angle in angles))
    return {"match_id": args.match, "fps": args.fps, "windows": results}, EXIT_OK


def _match_or_quarter_window(con, args) -> dict:
    """The whole match (every synced quarter), or one quarter with --period."""
    offsets = sync.period_offsets(con, args.match)
    lengths = dict(con.execute("SELECT period, max(period_secs) FROM events WHERE match_id = ? GROUP BY period",
                               [args.match]).fetchall())
    quarters = {p: (offsets[p], offsets[p] + lengths[p]) for p in sorted(offsets) if p in lengths}
    if args.period is not None:
        if args.period not in quarters:
            raise ValueError(f"Quarter {args.period} isn't synced; synced quarters: {sorted(quarters)}.")
        return {"label": f"Q{args.period}", "start_s": quarters[args.period][0], "end_s": quarters[args.period][1]}
    return {"label": "match", "start_s": min(a for a, _ in quarters.values()), "end_s": max(b for _, b in quarters.values())}


def cmd_objects_replay(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner
    from footylab.objects import replay

    refs = _split(args.chains)
    chain_ids = []
    for ref in refs:
        match_part, _, chain_part = ref.rpartition(":")
        if match_part and int(match_part) != args.match:
            raise ValueError(f"Chain {ref} is from another match than --match {args.match}.")
        chain_ids.append(int(chain_part))
    out_dir = Path(args.out_dir)
    results = []
    with connect(args.db_path, read_only=True) as con:
        plan = runner.prepare(con, args.match, (args.angle,))
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
        for chain_id in chain_ids:
            result = replay.render(con, args.match, chain_id, plan["videos"][args.angle], length_m, width_m,
                                   out_dir / f"chain_{args.match}_{chain_id}_{args.angle}.mp4", before_s=args.before,
                                   after_s=args.after)
            results.append(result)
            message(f"{result['chain']}: {result['seconds']} s, {result['transactions']} transactions -> {result['out']}")
    return results, EXIT_OK


def cmd_objects_setups(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.objects import setups

    with connect(args.db_path, read_only=True) as con:
        window = _match_or_quarter_window(con, args)
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
        rows = setups.setups(con, args.match, window["start_s"], window["end_s"], length_m, width_m)
        teams = sorted({r["team"] for r in rows if r.get("team")} | {
            row[0] for row in con.execute("SELECT DISTINCT squad_name FROM events WHERE match_id = ? AND squad_name IS NOT NULL",
                                          [args.match]).fetchall()})
    if args.kind:
        rows = [r for r in rows if r["kind"] == args.kind.replace("-", " ").replace("inside 50s", "inside 50")]
    if args.events:
        return rows, EXIT_OK
    return setups.summarise(rows, teams), EXIT_OK


def cmd_objects_players(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.objects import numbers, players

    angles = tuple(_split(args.angles)) or numbers.ALL_ANGLES
    if set(angles) - set(numbers.ALL_ANGLES):
        raise ValueError(f"--angles takes {', '.join(numbers.ALL_ANGLES)}.")
    with connect(args.db_path, read_only=True) as con:
        window = _match_or_quarter_window(con, args)
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
        start_s, end_s = window["start_s"], window["end_s"]
        paths = players.player_paths(players.named_rows(con, args.match, start_s, end_s, angles), length_m, width_m)
        paths = players.snap_to_fused(con, args.match, paths, start_s, end_s)
        rows = players.player_loads(con, args.match, paths, start_s, end_s)
        if args.player:
            rows = [r for r in rows if args.player.lower() in r["player"].lower()]
        if args.heatmaps:
            for row in rows:
                title = f"{row['player'] or 'No. ' + row['number']}  ·  {row['team']} #{row['number']}  ·  {window['label']}"
                out = Path(args.heatmaps) / players.heatmap_name(row["team"], row["number"], row["player"])
                row["heatmap"] = str(players.render_heatmap(con, args.match, paths[(row["team"], row["number"])],
                                                            row["team"], title, length_m, width_m, out))
    if not rows:
        print("No named players: import jersey-number reads first (`footylab objects numbers`).", file=sys.stderr)
    return rows, EXIT_OK


def _goal_chains(con, match_id: int, start_s: float, end_s: float, count: int) -> list[int]:
    """Up to `count` chains that ended in a goal inside the window, spread evenly through it."""
    offsets = sync.period_offsets(con, match_id)
    goals = [chain_id for chain_id, period, start in con.execute(
        "SELECT chain_id, period, start_secs FROM chains WHERE match_id = ? AND outcome = 'goal' ORDER BY period, start_secs",
        [match_id]).fetchall() if period in offsets and start_s <= offsets[period] + start <= end_s]
    if len(goals) <= count:
        return goals
    return [goals[round(i * (len(goals) - 1) / max(count - 1, 1))] for i in range(count)]


def cmd_report(args: argparse.Namespace) -> tuple[object, int]:
    from footylab import report
    from footylab.objects import players

    with connect(args.db_path, read_only=True) as con:
        window = _match_or_quarter_window(con, args)
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
        out_dir = Path(args.out_dir) / f"{args.match}-{window['label'].lower()}"
        message(f"Gathering the {window['label']} analyses ...")
        data = report.gather(con, args.match, window["label"], window["start_s"], window["end_s"], length_m, width_m)
        needs_opencv = args.heatmaps or args.replays
        if needs_opencv:
            try:
                import cv2  # noqa: F401  (heatmaps and replays draw with OpenCV)
            except ImportError:
                raise ValueError("Heatmaps and replays need OpenCV: pip install 'australian-football-analytics[cv]', "
                                 "or leave out --heatmaps and --replays.") from None
        heatmaps = {}
        if args.heatmaps:
            for row in data["players"]:
                name = players.heatmap_name(row["team"], row["number"], row["player"])
                title = f"{row['player'] or 'No. ' + row['number']}  ·  {row['team']} #{row['number']}  ·  {window['label']}"
                players.render_heatmap(con, args.match, data["paths"][(row["team"], row["number"])], row["team"], title,
                                       length_m, width_m, out_dir / "heatmaps" / name)
                heatmaps[(row["team"], row["number"])] = f"heatmaps/{name}"
            message(f"{len(heatmaps)} heatmaps drawn")
        replays = []
        if args.replays:
            from footylab.ground import runner
            from footylab.objects import replay

            video = runner.prepare(con, args.match, ("broadcast",))["videos"]["broadcast"]
            for chain_id in _goal_chains(con, args.match, window["start_s"], window["end_s"], args.replays):
                chain = replay.chain_info(con, args.match, chain_id)
                path = out_dir / "replays" / f"chain_{chain_id}.mp4"
                replay.render(con, args.match, chain_id, video, length_m, width_m, path)
                replays.append({"path": f"replays/{path.name}", "title": f"Q{chain['period']} {int(chain['start_secs']) // 60}:"
                                f"{int(chain['start_secs']) % 60:02d}  {chain['team']} goal"})
                message(f"replay {len(replays)}/{args.replays}: chain {chain_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    page = out_dir / "index.html"
    page.write_text(report.render(data, heatmaps, replays))
    return {"report": str(page), "players": len(data["players"]), "heatmaps": len(heatmaps), "replays": len(replays)}, EXIT_OK


def cmd_objects_contests(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.objects import contests

    by = tuple(_split(args.by)) or ("team", "zone")
    allowed = {"team", "zone", "period", "code", "cd_pressure", "chain_outcome"}
    if set(by) - allowed:
        raise ValueError(f"--by takes {', '.join(sorted(allowed))}.")
    with connect(args.db_path, read_only=True) as con:
        window = _match_or_quarter_window(con, args)
        rows = contests.contests(con, args.match, window["start_s"], window["end_s"])
    if args.events:
        return rows, EXIT_OK
    return contests.summarise(rows, by), EXIT_OK


def cmd_objects_shape(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.objects import shape

    with connect(args.db_path, read_only=True) as con:
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
        offsets = sync.period_offsets(con, args.match)
        lengths = dict(con.execute("SELECT period, max(period_secs) FROM events WHERE match_id = ? GROUP BY period",
                                   [args.match]).fetchall())
        quarter = {period: {"label": f"Q{period}", "start_s": offsets[period], "end_s": offsets[period] + lengths[period]}
                   for period in sorted(offsets) if period in lengths}
        if args.context:   # by ball zone, or after turnovers: whole match or one quarter
            window = _match_or_quarter_window(con, args)
            view = shape.shape_by_ball_zone if args.context == "ball-zone" else shape.after_turnovers
            return view(con, args.match, window["start_s"], window["end_s"], length_m, width_m), EXIT_OK
        if args.bounce is not None or args.centre_bounces or (args.period is not None and args.start and args.end):
            windows = _ground_windows(con, args)
        elif args.period is not None:   # a whole quarter
            windows = [quarter[args.period]]
        else:                           # each quarter and the whole match
            windows = [*quarter.values(), {"label": "match", "start_s": min(w["start_s"] for w in quarter.values()),
                                           "end_s": max(w["end_s"] for w in quarter.values())}]
        rows = []
        for w in windows:
            for team, phases in shape.team_shape(con, args.match, w["start_s"], w["end_s"], length_m, width_m).items():
                for phase, values in phases.items():
                    rows.append({"window": w["label"] or f"{w['start_s']}-{w['end_s']} s", "team": team, "phase": phase,
                                 **values})
    return rows, EXIT_OK


READ_PIECE_S = 180.0   # numbers are read in pieces this long: a quarter's detections at once don't fit in 4 GiB


def _pieces(window: dict, seconds: float) -> list[dict]:
    """The window cut into consecutive pieces of at most `seconds`, each starting a whole number of seconds after
    the window's start (so the once-a-second reading moments stay where they were)."""
    pieces, start = [], window["start_s"]
    while start < window["end_s"]:
        end = min(start + seconds, window["end_s"])
        pieces.append({**window, "label": None, "start_s": round(start, 3), "end_s": round(end, 3)})
        start = end
    return pieces


def cmd_objects_numbers(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner
    from footylab.objects import numbers, track

    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        angles = tuple(_split(args.angles)) or numbers.READ_ANGLES
        plan = runner.prepare(con, args.match, angles) if not args.import_reads else None
    if args.import_reads:   # reads made elsewhere: store each window's share
        reads = numbers.import_reads(Path(args.import_reads), Path(args.crops))
        results = []
        with connect(args.db_path, read_only=False) as con:
            for w in windows:
                inside = [r for r in reads if w["start_s"] <= r["video_s"] <= w["end_s"]]
                results.append({"window": w["label"] or f"{w['start_s']}-{w['end_s']} s",
                                "reads": numbers.save_reads(con, args.match, w["start_s"], w["end_s"], inside, "import")})
        return {"match_id": args.match, "windows": results}, EXIT_OK
    if args.number_model:   # the small classifier: reads on the CPU
        from footylab.objects.number_classifier import SmallReader

        reader, reader_name = SmallReader(Path(args.number_model), device=args.device), f"small:{Path(args.number_model).name}"
    else:
        reader, reader_name = numbers.Reader(device=args.device), numbers.READER
    windows = [piece for window in windows for piece in _pieces(window, READ_PIECE_S)]
    results = []
    for i, window in enumerate(windows):
        with connect(args.db_path, read_only=True) as con:
            rows = track.objects_in_window(con, args.match, window["start_s"], window["end_s"])
        frames_by_angle = {}
        for angle in angles:
            video = plan["videos"][angle]
            frames_by_angle[angle] = ((round(file_s - video["angle_offset_s"], 3), image) for file_s, image in runner.read_frames(
                Path(video["path"]), window["start_s"] + video["angle_offset_s"], window["end_s"] + video["angle_offset_s"] + 0.15,
                args.fps, video["width"], video["height"]))
        reads = numbers.read_numbers(frames_by_angle, rows, window["start_s"], reader)
        with connect(args.db_path, read_only=False) as con:
            stored = numbers.save_reads(con, args.match, window["start_s"], window["end_s"], reads, reader_name)
        confident = sum(r["number"] != "" and r["probability"] >= numbers.MIN_P for r in reads)
        results.append({"window": window["label"] or f"{window['start_s']}-{window['end_s']} s", "reads": stored,
                        "confident": confident})
        message(f"{i + 1}/{len(windows)} {results[-1]['window']}: {stored} reads, {confident} confident numbers")
    return {"match_id": args.match, "windows": results}, EXIT_OK


def cmd_load_roster(args: argparse.Namespace) -> tuple[object, int]:
    import csv

    from footylab.objects import numbers

    with open(args.csv, newline="") as f:
        players = [{"team": row["team"], "number": row["number"], "player": row["player"]} for row in csv.DictReader(f)]
    with connect(args.db_path, read_only=False) as con:
        stored = numbers.save_roster(con, args.match, players)
    return {"match_id": args.match, **stored, "teams": dict(Counter(p["team"] for p in players))}, EXIT_OK


def cmd_objects_review(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner
    from footylab.objects import review

    angles = tuple(_split(args.angles)) or runner.TRACK_ANGLES
    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        plan = runner.prepare(con, args.match, angles)
        _, length_m, width_m = keypoint_frames.venue_dimensions(con, args.match)
        results = []
        for window in windows:
            stem = window["label"].replace(" ", "_").replace(":", "m") or f"{window['start_s']:.0f}s"
            results.append(review.render(con, args.match, window, plan, length_m, width_m,
                                         Path(args.out_dir) / f"{stem}-objects.mp4", args.fps, angles, use_teams=args.teams))
    return {"match_id": args.match, "videos": results}, EXIT_OK


def cmd_objects_reproject(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.ground import runner
    from footylab.objects import track

    angles = tuple(_split(args.angles)) or runner.TRACK_ANGLES
    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        plan = runner.prepare(con, args.match, angles)
    sizes = {angle: (plan["videos"][angle]["width"], plan["videos"][angle]["height"]) for angle in angles}
    results = []
    for window in windows:
        with connect(args.db_path, read_only=False) as con:
            results.append({"window": window["label"] or f"{window['start_s']}-{window['end_s']} s",
                            **track.reproject(con, args.match, window["start_s"], window["end_s"], sizes)})
        message(f"{results[-1]['window']}: reprojected")
    return {"match_id": args.match, "windows": results}, EXIT_OK


def cmd_objects_teams(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.objects import team, track

    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        context = team.match_context(con, args.match)

    def load_windows():  # one window in memory at a time; the database is open only while reading it
        for window in windows:
            with connect(args.db_path, read_only=True) as con:
                yield team.load_window(con, args.match, window["start_s"], window["end_s"])

    models = team.learn_teams(load_windows, context)
    message(f"teams learnt over {len(windows)} window(s): seed camera {models.seed_camera}; "
            f"classifiers for {', '.join([models.seed_camera, *sorted(models.cameras)])}")
    results = []
    for window in windows:
        with connect(args.db_path, read_only=True) as con:
            rows = track.objects_in_window(con, args.match, window["start_s"], window["end_s"])
        calls = team.call_teams(rows, models)
        with connect(args.db_path, read_only=False) as con:
            counts = track.save_teams(con, args.match, window["start_s"], window["end_s"], rows, calls)
        results.append({"window": window["label"] or f"{window['start_s']}-{window['end_s']} s", "detections": counts})
        message(f"{results[-1]['window']}: {counts}")
    return {"match_id": args.match, "seed_camera": models.seed_camera,
            "cameras_with_teams": [models.seed_camera, *sorted(models.cameras)], "windows": results}, EXIT_OK


def cmd_objects_fuse(args: argparse.Namespace) -> tuple[object, int]:
    from footylab.objects import numbers, track
    from footylab.objects.fuse import fuse

    with connect(args.db_path, read_only=True) as con:
        windows = _ground_windows(con, args)
        roster = numbers.load_roster(con, args.match)
        fused = []
        for w in windows:
            rows = track.objects_in_window(con, args.match, w["start_s"], w["end_s"])
            reads = [] if args.no_numbers else numbers.load_reads(con, args.match, w["start_s"], w["end_s"])
            identities = numbers.track_identities(rows, reads, roster) if reads else None
            fused.append((w, fuse(rows, use_teams=args.teams, identities=identities, join_numbers=args.join_numbers)))
    with connect(args.db_path, read_only=False) as con:
        results = [{"window": w["label"] or f"{w['start_s']}-{w['end_s']} s",
                    **track.save_ground_players(con, args.match, w["start_s"], w["end_s"], players)} for w, players in fused]
    return {"match_id": args.match, "windows": results}, EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    # Options every command takes; attached to each leaf so they can go at the end of the line.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print the result as JSON on stdout")
    common.add_argument("--db", help="database file (default: $FOOTYLAB_DB or warehouse/footylab.duckdb)")

    parser = argparse.ArgumentParser(
        prog="footylab",
        description="AFL game vision and transaction analysis for coding agents.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"footylab {__version__}")
    groups = parser.add_subparsers(dest="group", required=True, metavar="{data,matches,stats,video,sync,clips,search,models,keypoints,ground,objects,report}")

    command = groups.add_parser("report", parents=[common],
                                help="one shareable HTML page of a match's (or a quarter's) analyses")
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--period", type=int, help="one quarter (default: the whole match)")
    command.add_argument("--out-dir", default="outputs/reports", help="where to write <match>-<window>/index.html")
    command.add_argument("--heatmaps", action="store_true", help="draw a heatmap per named player (needs OpenCV)")
    command.add_argument("--replays", type=int, default=0, metavar="N",
                         help="render N goal-chain replays from the broadcast (needs OpenCV and the video)")
    command.set_defaults(handler=cmd_report)

    data = groups.add_parser("data", help="load source files, inspect and verify the database")
    data_commands = data.add_subparsers(dest="command", required=True)

    command = data_commands.add_parser(
        "load-transactions", parents=[common],
        help="load a Champion Data transaction CSV (replaces events, matches and the derived chains)"
    )
    command.add_argument("csv", help="transaction export, e.g. 'assets/AFL Club TRX 2025.csv'")
    command.set_defaults(handler=cmd_load_transactions)

    command = data_commands.add_parser(
        "load-codes", parents=[common], help="load the statistic code dictionary (replaces stat_codes)"
    )
    command.add_argument("--xlsx", help="spreadsheet with Stat and Description columns")
    command.add_argument("--json-file", help="metadata JSON: a list of {code, name}")
    command.set_defaults(handler=cmd_load_codes)

    command = data_commands.add_parser(
        "load-tags", parents=[common], help="load SportsCode XML tag exports for one match (idempotent)"
    )
    command.add_argument("xml", nargs="+", help="SportsCode XML file(s)")
    command.add_argument("--match", type=int, required=True, help="match_id the tags belong to (see `footylab matches list`)")
    command.set_defaults(handler=cmd_load_tags)

    command = data_commands.add_parser(
        "load-roster", parents=[common],
        help="load a match's line-up (CSV with team, number, player; team as in the transactions' squad names)")
    command.add_argument("csv", help="line-up CSV, e.g. team,number,player / Melbourne,11,Max Gawn")
    command.add_argument("--match", type=int, required=True)
    command.set_defaults(handler=cmd_load_roster)

    command = data_commands.add_parser("status", parents=[common], help="which tables are loaded, with row counts")
    command.set_defaults(handler=cmd_status)

    command = data_commands.add_parser("schema", parents=[common], help="tables, columns, types and their meanings")
    command.add_argument("--table", help="describe only this table")
    command.set_defaults(handler=cmd_schema)

    command = data_commands.add_parser(
        "verify", parents=[common], help="integrity checks, e.g. scores rebuild from events (exit 4 on failure)"
    )
    command.set_defaults(handler=cmd_verify)

    matches = groups.add_parser("matches", help="find matches")
    match_commands = matches.add_subparsers(dest="command", required=True)
    command = match_commands.add_parser("list", parents=[common], help="list matches with scores")
    command.add_argument("--team", help="case-insensitive part of a team name, e.g. 'melb'")
    command.add_argument("--season", type=int)
    command.add_argument("--round", type=int, help="round number as exported (0 is Opening Round but also holds a September match)")
    command.set_defaults(handler=cmd_matches_list)

    stats_group = groups.add_parser("stats", help="player and team statistics from transaction codes")
    stats_commands = stats_group.add_subparsers(dest="command", required=True)
    command = stats_commands.add_parser("list", parents=[common], help="every stat, its codes and how it was verified")
    command.set_defaults(handler=cmd_stats_list)

    command = stats_commands.add_parser(
        "player", parents=[common], help="per-player counts; one row per player per match, or totals with --totals"
    )
    _add_event_filter_options(command, with_player=True)
    command.add_argument("--totals", dest="per_match", action="store_false",
                         help="one row per player summed over all matching matches, with a games column")
    command.add_argument("--per-game", action="store_true",
                         help="like --totals but each stat is averaged per game (2 decimals)")
    command.add_argument("--sort", help="sort by this stat, highest first")
    command.add_argument("--limit", type=int, help="return at most this many rows")
    command.set_defaults(handler=cmd_stats_player)

    command = stats_commands.add_parser(
        "team", parents=[common], help="per-team counts with the opponent's counts as <stat>_against"
    )
    _add_event_filter_options(command, with_player=False)
    command.add_argument("--totals", dest="per_match", action="store_false",
                         help="one row per team summed over all matching matches, with a games column")
    command.add_argument("--per-game", action="store_true",
                         help="like --totals but each stat is averaged per game (2 decimals)")
    command.set_defaults(handler=cmd_stats_team)

    video = groups.add_parser("video", help="register the video file for each camera angle of a match")
    video_commands = video.add_subparsers(dest="command", required=True)
    command = video_commands.add_parser("add", parents=[common], help="register (or replace) one angle's file")
    command.add_argument("path", help="video file")
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--angle", required=True, choices=videos.ANGLES)
    command.add_argument("--angle-offset", type=float, default=0.0,
                         help="seconds this angle's file runs ahead of the other angles (0 for aligned club exports; "
                              "the transaction-to-video offsets are separate, see `footylab sync`)")
    command.set_defaults(handler=cmd_video_add)
    command = video_commands.add_parser("list", parents=[common], help="registered videos")
    command.add_argument("--match", type=int)
    command.set_defaults(handler=cmd_video_list)

    sync_group = groups.add_parser("sync", help="line up transaction times with the match video")
    sync_commands = sync_group.add_subparsers(dest="command", required=True)
    command = sync_commands.add_parser(
        "fit", parents=[common],
        help="fit one offset per quarter from centre bounces in the tags and transactions (exit 4 if a quarter fails)",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--tag-code", default=sync.DEFAULT_TAG_CODE, help="SportsCode code of the anchor tags")
    command.add_argument("--tolerance", type=float, default=1.5, help="seconds an anchor pair may differ")
    command.set_defaults(handler=cmd_sync_fit)
    command = sync_commands.add_parser("show", parents=[common], help="saved offsets: video_s = period_secs + offset_s")
    command.add_argument("--match", type=int, required=True)
    command.set_defaults(handler=cmd_sync_show)

    clips_group = groups.add_parser("clips", help="cut highlight clips from the match video")
    clips_commands = clips_group.add_subparsers(dest="command", required=True)
    command = clips_commands.add_parser(
        "make", parents=[common],
        help="clip every moment matching --stats/--codes (and --player/--team/--periods) from each angle",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--chains", help="chain references to clip whole, e.g. 166431312:100 (from `footylab search`)")
    command.add_argument("--stats", help="stat names to clip, e.g. hitouts,clearances (see `footylab stats list`)")
    command.add_argument("--codes", help="raw statistic codes to clip, e.g. CEBO,GOAL")
    command.add_argument("--player", help="case-insensitive part of a player name, or a person_id")
    command.add_argument("--team", help="case-insensitive part of a team name")
    command.add_argument("--periods", help="quarters to include, e.g. 1,2")
    command.add_argument("--before", type=float, default=4.0, help="seconds before each moment (default 4)")
    command.add_argument("--after", type=float, default=6.0, help="seconds after each moment (default 6)")
    command.add_argument("--merge-gap", type=float, default=1.0, help="merge clips closer than this many seconds")
    command.add_argument("--angles", help=f"comma-separated subset of {','.join(videos.ANGLES)} (default: all registered)")
    command.add_argument("--layout", choices=["single", "grid"], default="single",
                         help="single: one file per angle; grid: all angles in one 2x2 file")
    command.add_argument("--reel", action="store_true", help="also join the clips into one reel per angle")
    command.add_argument("--limit", type=int, help="cut only the first N clips in match order")
    command.add_argument("--name", help="output folder name (default from player/team and stats)")
    command.add_argument("--out-dir", default="outputs/clips", help="root folder for clips (default outputs/clips)")
    command.add_argument("--no-label", action="store_true", help="don't burn the quarter, clock and player into the video")
    command.add_argument("--force", action="store_true", help="re-encode clips that already exist")
    command.add_argument("--dry-run", action="store_true", help="list the planned clips without encoding")
    command.set_defaults(handler=cmd_clips_make)

    search_group = groups.add_parser("search", help="find possession chains: exact filters, free text, similar chains")
    search_commands = search_group.add_subparsers(dest="command", required=True)
    command = search_commands.add_parser("chains", parents=[common],
                                         help="chains matching every filter (exact; use for counts, order, zones)")
    _add_chain_filter_options(command)
    command.add_argument("--limit", type=int, default=50, help="rows to return (default 50; total is always reported)")
    command.set_defaults(handler=cmd_search_chains)
    command = search_commands.add_parser("index", parents=[common],
                                         help="describe every chain in words and build the full-text index")
    command.set_defaults(handler=cmd_search_index)
    command = search_commands.add_parser("text", parents=[common],
                                         help="chains whose description best matches the words (BM25)")
    command.add_argument("query")
    _add_chain_filter_options(command)
    command.add_argument("--k", type=int, default=20, help="results to return (default 20)")
    command.set_defaults(handler=cmd_search_text)
    command = search_commands.add_parser("similar", parents=[common],
                                         help="chains most like one chain (position, shape, states, event mix)")
    command.add_argument("chain", help="reference <match_id>:<chain_id>, e.g. 166431312:6300")
    _add_chain_filter_options(command)
    command.add_argument("--k", type=int, default=10, help="results to return (default 10)")
    command.set_defaults(handler=cmd_search_similar)

    models = groups.add_parser("models", help="train, inspect and apply outcome models (e.g. xscore)")
    model_commands = models.add_subparsers(dest="command", required=True)
    model_dir = argparse.ArgumentParser(add_help=False)
    model_dir.add_argument("--model-dir", default=str(training.DEFAULT_MODEL_DIR),
                           help=f"where trained models live (default {training.DEFAULT_MODEL_DIR})")
    command = model_commands.add_parser("list", parents=[common, model_dir], help="models and whether they're trained")
    command.set_defaults(handler=cmd_models_list)
    command = model_commands.add_parser(
        "train", parents=[common, model_dir],
        help="cross-validate by match against a baseline, fit on all rows, save the model and its card",
    )
    command.add_argument("model", help=f"one of: {', '.join(MODELS)}")
    command.add_argument("--season", type=int, help="train on this season only (default: everything loaded)")
    command.add_argument("--folds", type=int, default=5, help="cross-validation folds (default 5)")
    command.set_defaults(handler=cmd_models_train)
    command = model_commands.add_parser("card", parents=[common, model_dir],
                                        help="a trained model's data, features and evaluation")
    command.add_argument("model")
    command.set_defaults(handler=cmd_models_card)
    command = model_commands.add_parser(
        "predict", parents=[common, model_dir],
        help="score rows, store them in predictions_<model>, and summarise predicted vs actual",
    )
    command.add_argument("model")
    command.add_argument("--match", type=int)
    command.add_argument("--season", type=int)
    command.add_argument("--by", choices=list(PREDICTION_GROUPS), default="player",
                         help="summarise per player (default), team, match, or list each row")
    command.add_argument("--limit", type=int, help="return at most this many rows")
    command.set_defaults(handler=cmd_models_predict)

    keypoints = groups.add_parser("keypoints", help="ground keypoint schema, frames to label, and the training dataset")
    keypoint_commands = keypoints.add_subparsers(dest="command", required=True)
    command = keypoint_commands.add_parser("schema", parents=[common],
                                           help="the AFL ground keypoints in metres for a venue (default: a table)")
    command.add_argument("--match", type=int, help="take the venue's length and width from this match")
    command.add_argument("--length", type=float, help="goal line to goal line in metres (without --match)")
    command.add_argument("--width", type=float, help="wing to wing in metres (without --match)")
    command.add_argument("--out", help="also write the full schema (keypoints and line drawings) to this JSON file")
    command.set_defaults(handler=cmd_keypoints_schema)
    command = keypoint_commands.add_parser(
        "frames", parents=[common],
        help="extract frames spread over playing time from each angle, with frames.json and schema.json, to label",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--per-angle", type=int, default=25, help="frames per angle (default 25)")
    command.add_argument("--angles", help=f"comma-separated, from {', '.join(videos.ANGLES)} (default: all registered)")
    command.add_argument("--seed", type=int, default=0, help="change it for a different batch of moments")
    command.add_argument("--out", required=True, help="folder for the frames (existing frames are reused)")
    command.set_defaults(handler=cmd_keypoints_frames)
    command = keypoint_commands.add_parser(
        "export", parents=[common],
        help="COCO keypoint dataset (train/valid/test) from labelled frames, ready for rfdetr or a Roboflow upload",
    )
    command.add_argument("frames_dir", help="the folder `footylab keypoints frames` wrote")
    command.add_argument("labels", help="labels JSON downloaded from the labelling page, or a folder of per-frame JSON")
    command.add_argument("--out", required=True, help="dataset folder to write")
    command.add_argument("--valid-periods", default="4", help="quarters held out for validation (default 4)")
    command.add_argument("--extra", action="append", default=[],
                         help="a folder `footylab keypoints import` wrote, to add to the dataset (repeatable)")
    command.set_defaults(handler=cmd_keypoints_export)
    command = keypoint_commands.add_parser(
        "import", parents=[common],
        help="convert ground keypoints labelled elsewhere (a Roboflow COCO export) into our schema, for export --extra",
    )
    command.add_argument("coco_dir", help="the export's folder (train/valid/test, each with _annotations.coco.json)")
    command.add_argument("--scheme", required=True, choices=sorted(keypoint_external.SCHEMES),
                         help="whose keypoint names the export uses")
    command.add_argument("--source", required=True, help="short name for where the labels came from; prefixes frame ids")
    command.add_argument("--match", type=int, help="our match, for frames named like ours (venue and quarter)")
    command.add_argument("--original-size", help="WIDTHxHEIGHT the images were taken at, if the export stretched them")
    command.add_argument("--angle", choices=videos.ANGLES,
                         help="camera view of the frames, when their names and classes don't say (sets which end is which)")
    command.add_argument("--out", required=True, help="folder to write the images, frames.json and labels.json")
    command.set_defaults(handler=cmd_keypoints_import)

    ground = groups.add_parser("ground", help="where the ground is in each camera's picture over a match (needs the keypoint model)")
    ground_commands = ground.add_subparsers(dest="command", required=True)
    command = ground_commands.add_parser(
        "calibrate", parents=[common],
        help="run the keypoint model over a window of the synced videos and store each camera's ground track",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--checkpoint", required=True, help="trained keypoint model, e.g. checkpoint_best_ema.pth")
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true",
                         help="every centre bounce in the match, --before/--after seconds around it")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--skip-done", action="store_true",
                         help="skip windows every angle already has a track for (carry on after an interruption)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of --centre-bounces)")
    command.add_argument("--start", help="match clock M:SS where the window starts")
    command.add_argument("--end", help="match clock M:SS where it ends")
    command.add_argument("--fps", type=float, default=2.0, help="frames per second to fit (default 2)")
    command.add_argument("--angles", help="comma-separated (default: side, behind_left, behind_right)")
    command.add_argument("--device", default="cpu", help="cpu or cuda")
    command.set_defaults(handler=cmd_ground_calibrate)
    command = ground_commands.add_parser(
        "project", parents=[common], help="ground metres of a pixel in one camera at a match moment (from its ground track)",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--angle", required=True, choices=videos.ANGLES)
    command.add_argument("--period", type=int, required=True, help="quarter, 1-4")
    command.add_argument("--clock", required=True, help="match clock M:SS")
    command.add_argument("--pixel", required=True, help="x,y in that camera's full-size frame")
    command.set_defaults(handler=cmd_ground_project)
    command = ground_commands.add_parser(
        "overlay", parents=[common],
        help="review video: the cameras side by side with their stored ground drawn on (needs OpenCV)",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--centre-bounces", action="store_true",
                         help="every centre bounce in the match, --before/--after seconds around it")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of --centre-bounces)")
    command.add_argument("--start", help="match clock M:SS where the window starts")
    command.add_argument("--end", help="match clock M:SS where it ends")
    command.add_argument("--fps", type=float, default=2.0, help="the rate the tracks were calibrated at (default 2)")
    command.add_argument("--angles", help="comma-separated (default: side, behind_left, behind_right)")
    command.add_argument("--out", required=True, help="mp4 file to write")
    command.set_defaults(handler=cmd_ground_overlay)
    command = ground_commands.add_parser(
        "clip", parents=[common],
        help="annotated full-size clips of one moment from each camera: the keypoint model's output and the ground fit",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--checkpoint", required=True, help="trained keypoint model, e.g. checkpoint_best_ema.pth")
    command.add_argument("--bounce", type=int, help="centre bounce number, 1 = the first of the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before the bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after the bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of --bounce)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--angles", help=f"comma-separated (default: all of {', '.join(videos.ANGLES)})")
    command.add_argument("--fps", type=float, default=5.0, help="frames per second to run the model on (default 5)")
    command.add_argument("--device", default="cpu", help="cpu or cuda")
    command.add_argument("--out-dir", required=True, help="folder for the clips, one mp4 per angle")
    command.set_defaults(handler=cmd_ground_clip)

    objects = groups.add_parser("objects", help="players, umpires and the ball: detected, tracked and placed on the ground")
    object_commands = objects.add_subparsers(dest="command", required=True)
    command = object_commands.add_parser(
        "track", parents=[common],
        help="detect and track players, umpires and the ball in each camera; ground positions from the ground tracks",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--checkpoint", required=True, help="trained detector, e.g. aflcv_models/rfdetr_player_ball/...pth")
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce in the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of bounces)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--fps", type=float, default=10.0, help="frames per second to detect and track (default 10)")
    command.add_argument("--angles", help="comma-separated (default: side, behind_left, behind_right)")
    command.add_argument("--device", default="cpu", help="cpu or cuda")
    command.add_argument("--skip-done", action="store_true", help="skip windows already tracked for every angle")
    command.set_defaults(handler=cmd_objects_track)
    command = object_commands.add_parser(
        "reproject", parents=[common],
        help="recompute the stored objects' ground positions from the current ground tracks (after recalibrating), "
             "without detecting again",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce in the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of bounces)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--angles", help="comma-separated (default: side, behind_left, behind_right)")
    command.set_defaults(handler=cmd_objects_reproject)
    command = object_commands.add_parser(
        "teams", parents=[common],
        help="name each detection's team from its colour, the laws' centre-bounce positions and the transactions "
             "(no kit descriptions); learnt over all the windows given, so give many (e.g. --centre-bounces --after 60)",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce in the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8; give 60 or so)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of bounces)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.set_defaults(handler=cmd_objects_teams)
    command = object_commands.add_parser(
        "fuse", parents=[common],
        help="merge the cameras' tracked people into one set on the ground and track them there (ground_players)",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce in the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of bounces)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--teams", action="store_true",
                         help="also keep people of different stored teams apart (not recommended yet: at ~85%% "
                              "per detection it refuses correct merges); people are labelled with teams either way")
    command.add_argument("--no-numbers", action="store_true",
                         help="ignore stored jersey-number reads (by default, when there are any, a ground track keeps "
                              "to one number)")
    command.add_argument("--join-numbers", action="store_true",
                         help="experimental: one number is one person on one track (long tracks, but names spread "
                              "wrongly in packs; see objects/fuse.py)")
    command.set_defaults(handler=cmd_objects_fuse)

    command = object_commands.add_parser(
        "replay", parents=[common],
        help="animated replay of possession chains: the video beside a top-down board of every tracked player and the ball",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--chains", required=True, help="chain references, e.g. 166431312:100 (from `search chains`)")
    command.add_argument("--angle", default="broadcast", help="the video beside the board (default broadcast)")
    command.add_argument("--before", type=float, default=3.0, help="seconds before the chain (default 3)")
    command.add_argument("--after", type=float, default=3.0, help="seconds after the chain (default 3)")
    command.add_argument("--out-dir", default="outputs/replays", help="folder for the videos (default outputs/replays)")
    command.set_defaults(handler=cmd_objects_replay)

    command = object_commands.add_parser(
        "setups", parents=[common],
        help="how each team stood at every centre bounce, ball-up, throw-in and inside-50 entry, and what came of it",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--period", type=int, help="one quarter (default: the whole match)")
    command.add_argument("--kind", choices=["centre-bounce", "ball-up", "throw-in", "inside-50"],
                         help="only one kind of set-up")
    command.add_argument("--events", action="store_true", help="one row per set-up instead of the summary")
    command.set_defaults(handler=cmd_objects_setups)

    command = object_commands.add_parser(
        "players", parents=[common],
        help="each player named by their jersey number: minutes placed, running per minute, where they played, heatmaps",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--period", type=int, help="one quarter (default: the whole match)")
    command.add_argument("--angles", help="cameras whose number reads name players, comma-separated "
                                          "(default: side,behind_left,behind_right)")
    command.add_argument("--player", help="only players whose name contains this")
    command.add_argument("--heatmaps", metavar="DIR", help="also write a heatmap PNG per player into DIR")
    command.set_defaults(handler=cmd_objects_players)

    command = object_commands.add_parser(
        "contests", parents=[common],
        help="numbers and pressure at the ball for every located transaction, joined to what its chain did",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--period", type=int, help="one quarter (default: the whole match)")
    command.add_argument("--by", help="group the summary by team, zone, period, code, cd_pressure or chain_outcome "
                                      "(comma-separated; default team,zone)")
    command.add_argument("--events", action="store_true", help="one row per transaction instead of the summary")
    command.set_defaults(handler=cmd_objects_contests)

    command = object_commands.add_parser(
        "shape", parents=[common],
        help="team shape (how far up the ground, length, width) and running per player-minute, with and without the ball",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce in the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (alone: the whole quarter)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--context", choices=["ball-zone", "turnovers"],
                         help="ball-zone: each team's shape by where the ball is from its own end, with and without it; "
                              "turnovers: how far each team moves in the 5 and 10 s after losing or winning the ball")
    command.set_defaults(handler=cmd_objects_shape)

    command = object_commands.add_parser(
        "numbers", parents=[common],
        help="read jersey numbers off the side camera's bigger players (number_reads), for fuse to use",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce in the match")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of bounces)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--fps", type=float, default=10.0, help="the rate the objects were tracked at (default 10)")
    command.add_argument("--device", default="cuda", help="cuda (recommended for Qwen) or cpu (enough with --number-model)")
    command.add_argument("--number-model", metavar="CHECKPOINT",
                         help="read with the small number classifier in this checkpoint instead of Qwen (fast on a CPU)")
    command.add_argument("--import-reads", help="instead of reading: a JSON of reads made elsewhere (crop id -> "
                                                "{number, p}); needs --crops")
    command.add_argument("--crops", help="with --import-reads: the crops JSON (id, video_s, track_id per crop)")
    command.add_argument("--angles", help="cameras to read, comma-separated (default: side; the behind-goal cameras "
                                          "name twice as many moments at the same precision but nudge fusion's counts "
                                          "up a little, see objects/numbers.py)")
    command.set_defaults(handler=cmd_objects_numbers)
    command = object_commands.add_parser(
        "review", parents=[common],
        help="review video: the cameras with boxes, track ids and trails over a top-down ground map (needs OpenCV)",
    )
    command.add_argument("--match", type=int, required=True)
    command.add_argument("--bounce", type=int, help="one centre bounce, 1 = the first of the match")
    command.add_argument("--centre-bounces", action="store_true", help="every centre bounce, one video each")
    command.add_argument("--before", type=float, default=2.0, help="seconds before each bounce (default 2)")
    command.add_argument("--after", type=float, default=8.0, help="seconds after each bounce (default 8)")
    command.add_argument("--period", type=int, help="quarter, 1-4 (instead of bounces)")
    command.add_argument("--start", help="match clock M:SS")
    command.add_argument("--end", help="match clock M:SS")
    command.add_argument("--fps", type=float, default=10.0, help="the rate the objects were tracked at (default 10)")
    command.add_argument("--angles", help="comma-separated (default: side, behind_left, behind_right)")
    command.add_argument("--out-dir", required=True, help="folder for the review videos")
    command.add_argument("--teams", action="store_true", help="also gate the fusion by stored team (not recommended yet); teams show either way")
    command.set_defaults(handler=cmd_objects_review)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.db_path = resolve_db_path(args.db)
    try:
        result, exit_code = args.handler(args)
    except (MissingDataError, FileNotFoundError) as error:
        message(f"error: {error}")
        return EXIT_MISSING_DATA
    except ValueError as error:
        message(f"error: {error}")
        return EXIT_USAGE
    except RuntimeError as error:  # e.g. ffmpeg failed
        message(f"error: {error}")
        return EXIT_ERROR
    emit(result, as_json=args.json)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
