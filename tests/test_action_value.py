"""Action values: next-score labels, carried positions, and ratings that flip with possession."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest
from conftest import AWAY, HOME, chain_row, write_transactions

from footylab.derive import build_derived_tables
from footylab.ingest.transactions import load_transactions
from footylab.models.action_value import build_dataset, rate_actions
from footylab.models.spec import DataFilter


@pytest.fixture
def dataset(tmp_path):
    home_chain = (100, 300, "Home FC", "CB", "GOAL")
    away_chain = (400, 600, "Away FC", "PG", "RUSH")
    events = [
        chain_row(100, "CBHO", HOME, home_chain, STDX=0.0, STDY=0.0, ZONE_LOGICAL_AFL="CB"),
        chain_row(150, "HBEF", HOME, home_chain, ZONE_LOGICAL_AFL="AM"),  # no position in the export
        chain_row(200, "KKLO", HOME, home_chain, STDX=40.0, STDY=5.0, ZONE_LOGICAL_AFL="AM"),
        chain_row(300, "GOAL", HOME, home_chain, STDX=60.0, STDY=2.0, ZONE_LOGICAL_AFL="F50"),
        chain_row(400, "MAUN", AWAY, away_chain, STDX=50.0, STDY=-10.0, ZONE_LOGICAL_AFL="D50"),
        chain_row(500, "KKIN", AWAY, away_chain, STDX=45.0, STDY=-8.0, ZONE_LOGICAL_AFL="D50"),
        # Away's opponent (Home) rushes it: a behind credited to Away, with no player.
        {**chain_row(600, "RUSH", AWAY, away_chain, STDX=-80.0, STDY=0.0), "PERSON_ID": "NA", "FULLNAME": "NA"},
    ]
    con = duckdb.connect()
    load_transactions(con, write_transactions(tmp_path / "trx.csv", events=events, home_score=6, away_score=1))
    build_derived_tables(con)
    return build_dataset(con, DataFilter())


def test_each_action_is_labelled_with_the_next_score_from_its_own_side(dataset):
    labelled = dataset.keys.assign(label=dataset.labels.to_numpy())

    assert list(labelled["code"]) == ["CBHO", "HBEF", "KKLO", "GOAL", "MAUN", "KKIN"]
    assert list(labelled["label"]) == ["our_goal"] * 4 + ["our_behind"] * 2  # the rushed behind counts for Away


def test_unlocated_actions_carry_the_last_position_and_x_points_at_each_teams_goal(dataset):
    features = dataset.features

    assert features.loc[1, ["x", "position_carried"]].tolist() == [0.0, 1]  # handball at the bounce position
    assert features.loc[3, "x"] == 60.0  # Home attacks towards +x
    assert features.loc[4, "x"] == -50.0  # Away's intercept is deep in its own defence


def test_ratings_flip_with_possession_and_reset_after_a_score():
    scored = pd.DataFrame({
        "match_id": 1, "period": 1, "match_trx_id": [1, 2, 3, 4], "sequence": 1,
        "team": ["Home", "Home", "Away", "Away"],
        "state_value": [0.5, 2.0, -1.0, 1.0],
        "follows_score": [0, 0, 0, 1],
    })

    rated = rate_actions(scored)

    # 0.5 - 0 at the quarter start; 2.0 - 0.5; Away's -1.0 against Home's 2.0 seen from Away (-2.0);
    # after a score the previous value resets to 0.
    assert rated["rating"].tolist() == [0.5, 1.5, 1.0, 1.0]
