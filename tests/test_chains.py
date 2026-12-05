"""Attack directions and possession chains derived from events, and the chain outcome dataset."""

from __future__ import annotations

import duckdb
import pytest
from conftest import AWAY, HOME, chain_row, write_transactions

from footylab.derive import build_derived_tables
from footylab.ingest.transactions import load_transactions
from footylab.models.chain_outcome import build_dataset
from footylab.models.spec import DataFilter


@pytest.fixture
def con(tmp_path):
    # Quarter 1: Home attacks towards +x (its F50 rows are at +x), Away towards -x.
    home_goal_chain = (100, 300, "Home FC", "CB", "GOAL")
    away_chain = (400, 500, "Away FC", "PG", "ORUSH")
    events = [
        chain_row(100, "CEBO", HOME, home_goal_chain, STDX=0.0, STDY=0.0, ZONE_LOGICAL_AFL="CB"),
        chain_row(200, "KKLO", HOME, home_goal_chain, STDX=30.0, STDY=5.0, ZONE_LOGICAL_AFL="AM"),
        chain_row(300, "GOAL", HOME, home_goal_chain, STDX=60.0, STDY=2.0, ZONE_LOGICAL_AFL="F50"),
        # Away intercepts in its defensive half (+x for Away) and later rushes a behind.
        chain_row(400, "MAUN", AWAY, away_chain, STDX=50.0, STDY=-10.0, ZONE_LOGICAL_AFL="D50"),
        chain_row(450, "HBEF", AWAY, away_chain, STDX=20.0, STDY=-5.0, ZONE_LOGICAL_AFL="DM"),
        chain_row(500, "RUSH", HOME, away_chain, STDX=80.0, STDY=0.0, ZONE_LOGICAL_AFL="F50"),
        # A throw-in nobody won before the next ball-up: no team in possession.
        chain_row(600, "THIN", HOME, (600, 600, "NA", "TI", "BU")),
    ]
    connection = duckdb.connect()
    load_transactions(connection, write_transactions(tmp_path / "trx.csv", events=events, home_score=7, away_score=0))
    build_derived_tables(connection)
    return connection


def test_attack_direction_is_read_from_each_teams_logical_zones(con):
    directions = dict(con.execute("SELECT team, attack_sign FROM attack_directions").fetchall())

    assert directions == {"Home FC": 1, "Away FC": -1}


def test_chain_positions_are_oriented_to_the_chain_teams_attacking_goal(con):
    away = con.execute("SELECT start_x, end_x FROM chains WHERE team = 'Away FC'").fetchone()

    assert away == (-50.0, -80.0)  # intercept deep in defence; ended at its own goal line (rushed behind)


def test_chain_outcome_points_and_margin(con):
    rows = con.execute(
        "SELECT team, outcome, points, margin_at_start, disposals FROM chains WHERE team IS NOT NULL ORDER BY chain_id"
    ).fetchall()

    assert rows == [("Home FC", "goal", 6, 0, 1), ("Away FC", "stoppage", -1, -6, 1)]


def test_chain_outcome_dataset_leaves_out_chains_without_a_team(con):
    dataset = build_dataset(con, DataFilter())

    assert list(dataset.labels) == ["goal", "stoppage"]
    assert dataset.features.loc[1, "start_x"] == -50.0
