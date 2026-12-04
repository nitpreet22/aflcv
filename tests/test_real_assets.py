"""Checks against the real 2025 export in assets/. Skipped where the licensed data isn't present."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from footylab import checks
from footylab.ingest.transactions import load_transactions
from footylab.stats import EventFilter, player_stats, resolve_stats

REAL_TRANSACTIONS = Path(__file__).resolve().parent.parent / "assets" / "AFL Club TRX 2025.csv"

pytestmark = pytest.mark.skipif(not REAL_TRANSACTIONS.exists(), reason="licensed transaction export not present")


def test_every_2025_match_score_rebuilds_from_its_events():
    con = duckdb.connect()
    counts = load_transactions(con, REAL_TRANSACTIONS)

    result = checks.check_scores_rebuild(con)

    assert counts["matches"] == 211
    assert result["passed"], result["mismatch_examples"]
    assert checks.check_event_key_unique(con)["passed"]


# Official per-player stats for 2025 R1 Melbourne v GWS (AFL Tables), MATCH_ID 166431312.
OFFICIAL_R1_MEL_GWS = {
    "Max Gawn": {"kicks": 12, "marks": 3, "handballs": 12, "disposals": 24, "behinds": 1, "hitouts": 46,
                 "tackles": 2, "clearances": 7, "contested_possessions": 14, "uncontested_possessions": 7},
    "Clayton Oliver": {"kicks": 10, "marks": 5, "handballs": 15, "disposals": 25, "tackles": 5,
                       "clearances": 5, "contested_possessions": 16, "uncontested_possessions": 12},
    "Toby Greene": {"kicks": 16, "marks": 5, "handballs": 7, "disposals": 23, "goals": 3, "behinds": 3,
                    "inside_50s": 5, "marks_inside_50": 3, "goal_assists": 2, "contested_marks": 1},
}


def test_every_shot_is_in_the_xscore_data_so_shots_and_rushed_behinds_rebuild_each_score():
    from footylab.models.spec import DataFilter
    from footylab.models.xscore import SHOT_CODES, build_dataset

    con = duckdb.connect()
    load_transactions(con, REAL_TRANSACTIONS)
    dataset = build_dataset(con, DataFilter(season=2025))
    points = dataset.keys.assign(points=dataset.labels.map({"goal": 6, "behind": 1, "miss": 0}))
    shot_points = points.groupby(["match_id", "team"])["points"].sum()
    rushed = con.execute(
        "SELECT match_id, squad_name AS team, count(*) AS rushed FROM events WHERE statistic_code = 'RUSH' GROUP BY ALL"
    ).df().set_index(["match_id", "team"])["rushed"]
    finals = con.execute(
        "SELECT match_id, home_squad AS team, home_score AS score FROM matches "
        "UNION ALL SELECT match_id, away_squad, away_score FROM matches"
    ).df().set_index(["match_id", "team"])["score"]

    rebuilt = shot_points.add(rushed, fill_value=0).reindex(finals.index, fill_value=0)
    assert set(dataset.keys["statistic_code"]) == set(SHOT_CODES)
    assert (rebuilt == finals).all(), finals[rebuilt != finals].head()


def test_chain_points_rebuild_every_final_score_and_directions_are_consistent():
    from footylab.derive import build_derived_tables

    con = duckdb.connect()
    load_transactions(con, REAL_TRANSACTIONS)
    build_derived_tables(con)

    mismatches = con.execute(
        """
        WITH team_points AS (  -- points scored by a team's chains, plus behinds its opponent rushed (ORUSH)
            SELECT match_id, team, sum(points) FILTER (WHERE points > 0) AS points FROM chains GROUP BY ALL
            UNION ALL
            SELECT match_id, opponent, count(*) FROM chains WHERE final_state = 'ORUSH' GROUP BY ALL
        ),
        totals AS (SELECT match_id, team, sum(points) AS points FROM team_points GROUP BY ALL)
        SELECT count(*) FROM totals JOIN matches USING (match_id)
        WHERE (team = home_squad AND points <> home_score) OR (team = away_squad AND points <> away_score)
        """
    ).fetchone()[0]
    opposite = con.execute(
        """
        SELECT bool_and(a.attack_sign = -b.attack_sign) FROM attack_directions AS a
        JOIN attack_directions AS b ON a.match_id = b.match_id AND a.period = b.period AND a.team < b.team
        """
    ).fetchone()[0]

    assert mismatches == 0
    assert opposite


def test_player_stats_match_official_numbers_for_the_footage_match():
    con = duckdb.connect()
    load_transactions(con, REAL_TRANSACTIONS)

    for player, expected in OFFICIAL_R1_MEL_GWS.items():
        rows = player_stats(con, EventFilter(match_id=166431312, player=player), resolve_stats(list(expected)), per_match=True)
        assert len(rows) == 1, player
        assert {stat: rows[0][stat] for stat in expected} == expected, player
