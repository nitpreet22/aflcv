"""Clip planning, ffmpeg output parsing, and an end-to-end cut from a generated test video."""

from __future__ import annotations

import json

import pytest

from footylab.clips import ClipRequest, Moment, make_clips, plan_clips
from footylab.media import escape_drawtext, parse_ffmpeg_info, probe

FFMPEG_INFO = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'Angle 1.mov':
  Duration: 02:16:37.65, start: 0.000000, bitrate: 6108 kb/s
  Stream #0:0[0x1](und): Video: h264 (Main) (avc1 / 0x31637661), yuv420p(tv, bt709/unknown/unknown, progressive), 1920x1080 [SAR 1:1 DAR 16:9], 5997 kb/s, 25.01 fps, 50 tbr, 600 tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo, fltp, 103 kb/s (default)
"""


def test_ffmpeg_info_gives_duration_size_rate_and_audio():
    info = parse_ffmpeg_info(FFMPEG_INFO)

    assert info.duration_s == pytest.approx(8197.65)
    assert (info.width, info.height, info.fps, info.has_audio) == (1920, 1080, 25.01, True)


def test_drawtext_escapes_colons_and_quotes():
    assert escape_drawtext("Q1 03:22 O'Halloran") == "Q1 03\\:22 O\\'Halloran"


def _moment(video_s: float, trx: int) -> Moment:
    return Moment(trx, 1, int(video_s), video_s, "CBHO", "Max Gawn", "Melbourne")


def test_close_moments_merge_into_one_clip_and_windows_stay_inside_the_video():
    moments = [_moment(2.0, 1), _moment(9.0, 2), _moment(40.0, 3)]
    request = ClipRequest(match_id=1, before_s=4, after_s=6, merge_gap_s=1)

    clips = plan_clips(moments, request, video_duration_s=44.0)

    assert [(clip.start_s, clip.end_s, len(clip.moments)) for clip in clips] == [(0.0, 15.0, 2), (36.0, 44.0, 1)]


def test_limit_keeps_the_first_clips():
    moments = [_moment(t, i) for i, t in enumerate([10.0, 30.0, 50.0])]

    clips = plan_clips(moments, ClipRequest(match_id=1, limit=2), video_duration_s=100.0)

    assert [clip.index for clip in clips] == [1, 2]


def test_clips_are_cut_per_angle_joined_into_reels_and_listed_in_a_manifest(synced_match):
    con, tmp_path = synced_match
    request = ClipRequest(match_id=900001, stats=["hitouts"], player="gawn", before_s=1, after_s=2,
                          reel=True, out_dir=tmp_path / "clips")

    summary = make_clips(con, request)

    assert (summary["moments"], summary["clips"], summary["files_encoded"]) == (2, 2, 4)
    assert summary["clip_list"][0]["start_s"] == 4.0  # 3 s on the clock + 2 s offset - 1 s before
    reel = probe(tmp_path / "clips" / "900001" / "gawn-hitouts" / "reel_broadcast.mp4")
    assert reel.duration_s == pytest.approx(6.0, abs=0.2)
    manifest = json.loads((tmp_path / "clips" / "900001" / "gawn-hitouts" / "manifest.json").read_text())
    assert manifest["request"]["player"] == "gawn"


def test_rerunning_keeps_existing_clips_and_grid_layout_puts_two_angles_side_by_side(synced_match):
    con, tmp_path = synced_match
    request = ClipRequest(match_id=900001, codes=["CBHO"], layout="grid", before_s=1, after_s=1,
                          out_dir=tmp_path / "clips", name="grid")

    first = make_clips(con, request)
    second = make_clips(con, request)

    assert (first["files_encoded"], second["files_encoded"], second["files_kept"]) == (1, 0, 1)
    grid = probe(tmp_path / "clips" / "900001" / "grid" / "001_q1_00m03s_grid.mp4")
    assert (grid.width, grid.height) == (1920, 540)


def test_reusing_a_folder_with_different_clip_windows_is_refused(synced_match):
    con, tmp_path = synced_match
    first = ClipRequest(match_id=900001, codes=["BUHO"], before_s=1, after_s=1, out_dir=tmp_path / "clips", name="buho")
    make_clips(con, first)

    with pytest.raises(ValueError, match="before_s 1 -> 3.0"):
        make_clips(con, ClipRequest(**{**vars(first), "before_s": 3.0}))


def test_dry_run_plans_without_writing(synced_match):
    con, tmp_path = synced_match

    summary = make_clips(
        con, ClipRequest(match_id=900001, codes=["BUHO"], dry_run=True, reel=True, out_dir=tmp_path / "clips")
    )

    assert summary["clips"] == 1
    assert summary["reels"]["broadcast"].endswith("reel_broadcast.mp4")
    assert not (tmp_path / "clips").exists()
