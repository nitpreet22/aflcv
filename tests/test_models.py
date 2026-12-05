"""xScore features, and training/prediction through the shared model procedure."""

from __future__ import annotations

import json
import random

import duckdb
import pandas as pd
import pytest
from conftest import write_transactions

from footylab.ingest.transactions import load_transactions
from footylab.models import get_model, training
from footylab.models.spec import DataFilter
from footylab.models.xscore import shot_geometry


def test_a_shot_from_directly_in_front_sees_the_whole_goal_mouth():
    geometry = shot_geometry(pd.Series([60.0]), pd.Series([0.0]), pd.Series([160]))

    assert geometry.loc[0, "distance_m"] == pytest.approx(20.0)
    assert geometry.loc[0, "goal_angle_deg"] == pytest.approx(18.18, abs=0.01)  # 2 * atan(3.2 / 20)


def test_the_nearer_end_is_the_goal_being_kicked_at_and_wide_shots_see_less():
    front = shot_geometry(pd.Series([-60.0]), pd.Series([0.0]), pd.Series([160]))
    wide = shot_geometry(pd.Series([-60.0]), pd.Series([25.0]), pd.Series([160]))

    assert front.loc[0, "distance_m"] == pytest.approx(20.0)
    assert wide.loc[0, "goal_angle_deg"] < front.loc[0, "goal_angle_deg"] / 2


def _synthetic_season(path, matches: int = 6, shots_per_match: int = 40):
    """Shots whose chance of a goal falls with distance, plus one off-the-ground goal per match."""
    rng = random.Random(7)
    rows = []
    for match in range(matches):
        for shot in range(shots_per_match):
            distance = rng.uniform(5, 55)
            roll = rng.random()
            code = "GOAL" if roll < 1.1 - distance / 50 else ("BEHI" if roll < 0.9 else "SHOT")
            rows.append({"MATCH_ID": 800000 + match, "MATCH_TRX_ID": shot, "SEQUENCE": 1, "PERIOD_SECS": shot * 30,
                         "STATISTIC_CODE": code, "PERSON_ID": f"{100 + shot % 5}.0", "FULLNAME": f"Player {shot % 5}",
                         "SQUAD_NAME": "Home FC", "TRUEX": 80 - distance, "TRUEY": rng.uniform(-10, 10),
                         "PARAM1": "MARK", "PARAM2": "SET_SHOT", "PARAM3": "ZONE_2", "PARAM4": "M15_30"})
        rows.append({"MATCH_ID": 800000 + match, "MATCH_TRX_ID": 999, "SEQUENCE": 1, "PERIOD_SECS": 1500,
                     "STATISTIC_CODE": "GOAL", "PERSON_ID": "100.0", "FULLNAME": "Player 0", "SQUAD_NAME": "Home FC",
                     "PARAM1": "GENERAL_PLAY", "PARAM2": "OFF_GROUND", "PARAM3": "DIRECTLY_IN_FRONT", "PARAM4": "M0_15"})
    return write_transactions(path, events=rows)


@pytest.fixture
def trained(tmp_path):
    con = duckdb.connect()
    load_transactions(con, _synthetic_season(tmp_path / "season.csv"))
    model_dir = tmp_path / "models"
    card = training.train(con, get_model("xscore"), DataFilter(), folds=3, model_dir=model_dir)
    return con, model_dir, card


def test_training_keeps_shots_without_coordinates_and_reports_model_and_baseline(trained):
    _, model_dir, card = trained

    assert card["training_data"]["rows"] == 6 * 41
    assert set(card["evaluation"]) >= {"model", "baseline"}
    assert card["evaluation"]["model"]["total_actual"] == card["evaluation"]["baseline"]["total_actual"]
    assert json.loads((model_dir / "xscore" / "card.json").read_text())["model"] == "xscore"


def test_predicting_twice_replaces_the_stored_predictions(trained):
    con, model_dir, _ = trained
    spec = get_model("xscore")

    training.predict(con, spec, DataFilter(match_id=800000), model_dir=model_dir)
    scored = training.predict(con, spec, DataFilter(match_id=800000), model_dir=model_dir)

    stored = con.execute("SELECT count(*) FROM predictions_xscore").fetchone()[0]
    assert stored == len(scored) == 41
    probabilities = scored[["p_goal", "p_behind", "p_miss"]].sum(axis=1)
    assert probabilities.round(6).eq(1).all()
    assert (scored["xscore"] == 6 * scored["p_goal"] + scored["p_behind"]).all()


def test_training_needs_at_least_as_many_matches_as_folds(tmp_path):
    con = duckdb.connect()
    load_transactions(con, _synthetic_season(tmp_path / "season.csv", matches=2))

    with pytest.raises(ValueError, match="need at least 5"):
        training.train(con, get_model("xscore"), DataFilter(), folds=5, model_dir=tmp_path / "models")
