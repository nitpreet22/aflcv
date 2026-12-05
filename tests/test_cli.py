"""Small helpers inside the command line."""

from __future__ import annotations

from footylab.cli import _pieces


def test_a_long_window_is_read_in_pieces_that_keep_the_whole_second_moments():
    window = {"label": "Q1", "start_s": 46.43, "end_s": 46.43 + 400}

    pieces = _pieces(window, 180.0)

    assert [(p["start_s"], p["end_s"]) for p in pieces] == [(46.43, 226.43), (226.43, 406.43), (406.43, 446.43)]
    assert all((p["start_s"] - window["start_s"]) % 1 == 0 for p in pieces)   # reading moments don't move


def test_a_short_window_is_one_piece():
    assert len(_pieces({"label": None, "start_s": 10.0, "end_s": 20.0}, 180.0)) == 1
