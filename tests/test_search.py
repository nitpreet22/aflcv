"""Finding chains by exact filters, free text and similarity, and clipping whole chains."""

from __future__ import annotations

import duckdb
import pytest
from conftest import AWAY, HOME, chain_row, write_transactions

from footylab.clips import ClipRequest, Moment, plan_clips
from footylab.derive import build_derived_tables
from footylab.ingest.transactions import load_transactions
from footylab.search import ChainFilter, build_text_index, find_chains, parse_chain_ref, similar_chains, text_search
from footylab.warehouse import MissingDataError


@pytest.fixture
def con(tmp_path):
    centre_goal = (100, 300, "Home FC", "CB", "GOAL")  # hitout won, inside 50 on the 2nd disposal, goal
    intercept = (400, 500, "Away FC", "PG", "TO")  # intercept mark, turned over in its defensive 50
    second_goal = (600, 800, "Home FC", "CB", "GOAL")  # like the first, but inside 50 on the 3rd disposal
    pressure = {"PRESSURE_PLAYER_ID": "2.0", "PRESSURE_LEVEL": "Closing"}
    events = [
        chain_row(100, "CBHO", HOME, centre_goal, STDX=0.0, STDY=0.0, ZONE_LOGICAL_AFL="CB"),
        chain_row(150, "HBEF", HOME, centre_goal, STDX=5.0, STDY=2.0, ZONE_LOGICAL_AFL="AM", **pressure),
        chain_row(200, "KKLO", HOME, centre_goal, STDX=40.0, STDY=5.0, ZONE_LOGICAL_AFL="AM"),
        chain_row(210, "IN50", HOME, centre_goal, STDX=55.0, STDY=5.0, ZONE_LOGICAL_AFL="F50"),
        chain_row(300, "GOAL", HOME, centre_goal, STDX=60.0, STDY=2.0, ZONE_LOGICAL_AFL="F50"),
        chain_row(400, "MAUN", AWAY, intercept, STDX=50.0, STDY=-10.0, ZONE_LOGICAL_AFL="D50"),
        chain_row(500, "KKCL", AWAY, intercept, STDX=45.0, STDY=-8.0, ZONE_LOGICAL_AFL="D50", FINAL_ZONE_LOGICAL="D50"),
        chain_row(600, "CBHO", HOME, second_goal, STDX=0.0, STDY=0.0, ZONE_LOGICAL_AFL="CB"),
        chain_row(650, "HBEF", HOME, second_goal, STDX=5.0, STDY=2.0, ZONE_LOGICAL_AFL="AM"),
        chain_row(700, "HBEF", HOME, second_goal, STDX=20.0, STDY=2.0, ZONE_LOGICAL_AFL="AM"),
        chain_row(705, "KKLO", HOME, second_goal, STDX=40.0, STDY=5.0, ZONE_LOGICAL_AFL="AM"),
        chain_row(710, "IN50", HOME, second_goal, STDX=55.0, STDY=5.0, ZONE_LOGICAL_AFL="F50"),
        chain_row(800, "GOAL", HOME, second_goal, STDX=60.0, STDY=2.0, ZONE_LOGICAL_AFL="F50"),
    ]
    for row in events:
        row.setdefault("ZONE_LOGICAL_INITIAL", "CB" if row["INITIAL_STATE"] == "CB" else "D50")
    connection = duckdb.connect()
    load_transactions(connection, write_transactions(tmp_path / "trx.csv", events=events, home_score=12, away_score=0))
    build_derived_tables(connection)
    return connection


def _refs(result: dict) -> list[str]:
    return [row["chain"] for row in result["chains"]]


def test_exact_filters_combine_start_hitout_and_inside_50_within(con):
    within_two = find_chains(con, ChainFilter(starts=["cb"], hitout_won=True, inside_50_within=2))
    within_three = find_chains(con, ChainFilter(starts=["cb"], hitout_won=True, inside_50_within=3))

    assert _refs(within_two) == ["900001:100"]
    assert _refs(within_three) == ["900001:100", "900001:600"]


def test_turnovers_by_end_zone_and_pressure_and_score_outcomes(con):
    assert _refs(find_chains(con, ChainFilter(outcomes=["turnover"], end_zones=["d50"]))) == ["900001:400"]
    assert _refs(find_chains(con, ChainFilter(min_pressured=1))) == ["900001:100"]
    assert find_chains(con, ChainFilter(outcomes=["score"]))["total"] == 2


def test_limit_keeps_the_total_count(con):
    result = find_chains(con, ChainFilter(team="Home FC"), limit=1)

    assert (result["total"], result["returned"]) == (2, 1)


def test_unknown_filter_values_list_the_valid_ones(con):
    with pytest.raises(ValueError, match="Valid: cb, bu, ti, ki, pg"):
        find_chains(con, ChainFilter(starts=["centre"]))
    with pytest.raises(ValueError, match="<match_id>:<chain_id>"):
        parse_chain_ref("6300")


def test_text_search_finds_the_intercept(con):
    try:
        build_text_index(con)
    except MissingDataError as error:
        pytest.skip(str(error))

    result = text_search(con, "intercept", ChainFilter(), k=5)

    assert _refs(result) == ["900001:400"]
    assert "won the ball back (intercept)" in result["chains"][0]["description"]


def test_the_most_similar_chain_to_a_centre_bounce_goal_is_the_other_one(con):
    result = similar_chains(con, "900001:100", ChainFilter(), k=2)

    assert result["reference"]["chain"] == "900001:100"
    assert _refs(result) == ["900001:600", "900001:400"]
    assert result["chains"][0]["similarity"] > result["chains"][1]["similarity"]


def test_a_chain_clip_runs_from_its_first_to_its_last_event_plus_padding():
    chain = Moment(100, 1, 0, video_s=50.0, code="CB->goal", player=None, team="Home FC", end_video_s=66.0)

    clips = plan_clips([chain], ClipRequest(match_id=1, before_s=2, after_s=3), video_duration_s=1000.0)

    assert (clips[0].start_s, clips[0].end_s) == (48.0, 69.0)
