"""Fitting the per-quarter offset between the game clock and the match video."""

from __future__ import annotations

import duckdb
import pytest
from conftest import write_transactions

from footylab.ingest.sportscode import load_tags
from footylab.ingest.transactions import load_transactions
from footylab.sync import fit_match, fit_offset, period_offsets, save_fits
from footylab.warehouse import MissingDataError


def test_offset_is_found_when_the_tagger_skipped_a_bounce_and_a_chain_restarted():
    # Bounces at 0, 71, 315 and 619 s on the game clock; the video is 46.43 s ahead.
    tag_times = [46.43, 117.43, 665.43]  # the bounce at 315 s wasn't tagged
    event_times = [0.0, 71.0, 315.0, 325.0, 619.0]  # a chain restart at 325 s looks like a bounce

    offset, matched, residual = fit_offset(tag_times, event_times, tolerance_s=1.5)

    assert offset == pytest.approx(46.43)
    assert matched == 3
    assert residual == pytest.approx(0.0, abs=1e-9)


def test_no_offset_when_fewer_than_two_anchors_agree():
    offset, matched, _ = fit_offset([10.0, 500.0], [0.0, 200.0], tolerance_s=1.5)

    assert offset is None
    assert matched == 1


SYNC_TAGS_XML = """<file><ALL_INSTANCES>
<instance><ID>1</ID><start>46.43</start><end>56.43</end><code>Centre Bounces</code>
<label><group>QTR</group><text>1</text></label></instance>
<instance><ID>2</ID><start>117.43</start><end>127.43</end><code>Centre Bounces</code>
<label><group>QTR</group><text>1</text></label></instance>
</ALL_INSTANCES></file>"""


def test_fit_match_uses_centre_bounce_chain_starts_and_quarter_labels(tmp_path):
    bounce = {"STATISTIC_CODE": "CEBO", "SQUAD_NAME": "Home FC", "SEQUENCE": 1}
    events = [
        {**bounce, "MATCH_TRX_ID": 100, "PERIOD_SECS": 0, "INITIAL_TRX_ID": 100},
        {**bounce, "MATCH_TRX_ID": 300, "PERIOD_SECS": 71, "INITIAL_TRX_ID": 300},
        # A goal in the chain started at 300 is not an anchor.
        {"MATCH_TRX_ID": 310, "SEQUENCE": 1, "PERIOD_SECS": 90, "STATISTIC_CODE": "GOAL", "INITIAL_TRX_ID": 300},
    ]
    xml = tmp_path / "tags.xml"
    xml.write_text(SYNC_TAGS_XML)
    con = duckdb.connect()
    load_transactions(con, write_transactions(tmp_path / "trx.csv", events=events, home_score=6, away_score=0))
    load_tags(con, xml, match_id=900001)

    fits = fit_match(con, 900001)
    save_fits(con, 900001, fits, method="test")

    assert [(fit.period, fit.anchors_matched) for fit in fits] == [(1, 2)]
    assert period_offsets(con, 900001) == {1: pytest.approx(46.43)}


def test_period_offsets_say_how_to_sync_an_unsynced_match():
    con = duckdb.connect()
    save_fits(con, 1, [], method="test")

    with pytest.raises(MissingDataError, match="footylab sync fit --match 2"):
        period_offsets(con, 2)
