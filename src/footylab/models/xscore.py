"""xScore: the expected points from a shot at goal.

A shot is a GOAL, BEHI (behind) or SHOT (missed, no score) row. The model predicts P(goal),
P(behind) and P(miss), and xScore = 6 P(goal) + 1 P(behind).

Features:
- distance to the centre of the goal and the angle of the goal mouth the kicker sees, from the
  shot's ground position. Coordinates aren't oriented by attacking direction, so the nearer end
  (the sign of x) is taken as the goal being kicked at.
- Champion Data's own shot labels: source (general play, mark, free, 50 m penalty), shot type
  (set shot, snap, on the run, off the ground), angle zone and distance band. Off-the-ground shots
  have no coordinates in the export; they keep missing distance and angle (XGBoost handles
  missing values) and rely on the zone and band.
- pressure and kick intent from the kick row recorded with the shot (same player, within 2 s);
  `kick_row_found` says whether there was one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footylab.models.spec import DataFilter, Dataset, ModelSpec

GOAL_WIDTH_M = 6.4
SHOT_CODES = {"GOAL": "goal", "BEHI": "behind", "SHOT": "miss"}
KICK_CODE_PATTERN = "KK(SH|LO|IN|CL|BW|GKE|GKI|GKC)"

SHOTS_SQL = f"""
WITH shots AS (
    SELECT e.*, coalesce(e.truex, e.stdx * e.venue_length / 160.0) AS x_m,
           coalesce(e.truey, e.stdy * e.venue_width / 141.0) AS y_m
    FROM events AS e
    WHERE e.statistic_code IN ('GOAL', 'BEHI', 'SHOT') AND e.person_id IS NOT NULL AND {{where}}
),
kicks AS (
    SELECT match_id, person_id, period, period_secs, pressure_level, kick_intent
    FROM events WHERE regexp_full_match(statistic_code, '{KICK_CODE_PATTERN}')
),
paired AS (
    SELECT s.*, k.pressure_level AS kick_pressure, k.kick_intent AS kick_intent_of_shot,
           k.match_id IS NOT NULL AS kick_row_found,
           row_number() OVER (
               PARTITION BY s.match_id, s.match_trx_id ORDER BY abs(k.period_secs - s.period_secs)
           ) AS nearest
    FROM shots AS s
    LEFT JOIN kicks AS k
      ON k.match_id = s.match_id AND k.person_id = s.person_id AND k.period = s.period
     AND abs(k.period_secs - s.period_secs) <= 2
)
SELECT match_id, match_trx_id, season_id, group_round_no AS round, period, period_secs, person_id,
       fullname AS player, squad_name AS team, venue_name, statistic_code, x_m, y_m, venue_length,
       param1 AS shot_source, param2 AS shot_type, param3 AS angle_zone, param4 AS distance_band,
       kick_pressure, kick_intent_of_shot, kick_row_found
FROM paired WHERE nearest = 1
ORDER BY match_id, period, period_secs, match_trx_id
"""

NUMERIC = ["distance_m", "goal_angle_deg", "abs_y_m", "kick_row_found"]
CATEGORICAL = ["shot_source", "shot_type", "angle_zone", "distance_band", "kick_pressure", "kick_intent"]


def shot_geometry(x_m: pd.Series, y_m: pd.Series, venue_length: pd.Series) -> pd.DataFrame:
    """Distance to the goal centre and the goal-mouth angle (degrees) seen from each shot."""
    to_goal_line = (venue_length / 2 - x_m.abs()).clip(lower=0.1)  # metres in front of the goal line
    distance = np.hypot(to_goal_line, y_m)
    half_width = GOAL_WIDTH_M / 2
    angle = np.degrees(np.abs(np.arctan2(half_width - y_m, to_goal_line) - np.arctan2(-half_width - y_m, to_goal_line)))
    return pd.DataFrame({"distance_m": distance, "goal_angle_deg": angle, "abs_y_m": y_m.abs()})


def build_dataset(con, data_filter: DataFilter) -> Dataset:
    where, parameters = data_filter.where_clause()
    shots = con.execute(SHOTS_SQL.format(where=where), parameters).df()
    geometry = shot_geometry(shots["x_m"], shots["y_m"], shots["venue_length"])
    features = pd.concat(
        [
            geometry,
            pd.DataFrame(
                {
                    "kick_row_found": shots["kick_row_found"].astype(int),
                    "shot_source": shots["shot_source"].fillna("unknown"),
                    "shot_type": shots["shot_type"].fillna("unknown"),
                    "angle_zone": shots["angle_zone"].fillna("unknown"),
                    "distance_band": shots["distance_band"].fillna("unknown"),
                    "kick_pressure": shots["kick_pressure"].fillna("none_recorded"),
                    "kick_intent": shots["kick_intent_of_shot"].fillna("none_recorded"),
                }
            ),
        ],
        axis=1,
    )
    keys = shots[["match_id", "match_trx_id", "season_id", "round", "period", "period_secs", "person_id",
                  "player", "team", "venue_name", "statistic_code"]]
    labels = shots["statistic_code"].map(SHOT_CODES)
    return Dataset(keys=keys, features=features, labels=labels, numeric_features=NUMERIC,
                   categorical_features=CATEGORICAL)


def _preprocessor(numeric: list[str], categorical: list[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
        ]
    )


def make_estimator(dataset: Dataset):
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    booster = XGBClassifier(
        objective="multi:softprob", n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, eval_metric="mlogloss", n_jobs=4,
    )
    return Pipeline([("features", _preprocessor(NUMERIC, CATEGORICAL)), ("model", booster)])


def make_baseline(dataset: Dataset):
    """Multinomial logistic regression on distance and angle alone (median-filled when missing)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    distance_and_angle = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return Pipeline(
        [("features", ColumnTransformer([("geometry", distance_and_angle, ["distance_m", "goal_angle_deg"])])),
         ("model", LogisticRegression(max_iter=1000))]
    )


def expected_points(probabilities: pd.DataFrame) -> pd.Series:
    return 6 * probabilities["goal"] + probabilities["behind"]


SPEC = ModelSpec(
    name="xscore",
    description="Expected points of a shot at goal: P(goal), P(behind), P(miss); xscore = 6 P(goal) + P(behind).",
    unit="shot",
    classes=("goal", "behind", "miss"),
    build_dataset=build_dataset,
    make_estimator=make_estimator,
    make_baseline=make_baseline,
    baseline_description="multinomial logistic regression on distance and goal-mouth angle",
    value_from_probabilities=expected_points,
    value_name="xscore",
    class_values={"goal": 6.0, "behind": 1.0, "miss": 0.0},
)
