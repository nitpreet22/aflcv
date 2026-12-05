"""Action value: what each on-ball action is worth in points (VAEP, after Decroos et al., for AFL).

For every action (kick, handball, mark, ground ball, hitout, tackle, spoil, shot, ...), the model
predicts how the next score within the following 10 actions goes, seen from the acting team:
its goal, its behind, the opponent's goal, the opponent's behind, or no score. The state value is

    value = 6 P(our goal) + P(our behind) - 6 P(their goal) - P(their behind)

and an action's rating is how much it changed that value: its value minus the previous action's
value seen from the same team (negated when the previous action was the opponent's). The value
resets to 0 at the start of a quarter and after every score, because play restarts. Summed per
player, ratings say how many points of scoring position a player created or prevented.

Positions: handballs and tackles carry no coordinates in the export, so actions take the last
known position in the quarter (`position_carried` marks these). x is oriented so the acting team
attacks towards +80 (a standard 160 m ground).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from footylab.models.spec import DataFilter, Dataset, ModelSpec
from footylab.stats import HANDBALL_CODES, KICK_CODES

LOOKAHEAD_ACTIONS = 10
GOAL_X = 80.0  # attacking goal line on the standard ground
GOAL_WIDTH_M = 6.4

ACTION_TYPES: dict[str, tuple[str, ...]] = {
    "kick": KICK_CODES,
    "handball": HANDBALL_CODES,
    "receive": ("HBRE",),
    "mark": ("MAUN", "MACO", "MAOL", "MAPA"),
    "ground_ball": ("GELO", "GELC", "GEHA", "GEHC", "GERU", "GATH", "GATHH", "OGATH"),
    "hitout": ("CBHO", "BUHO", "TIHO"),
    "tackle": ("TACK", "TACKY", "TACKD", "RDTAD", "RDTDK"),
    "spoil": ("SPOI",),
    "smother": ("SMOTH",),
    "knock_on": ("KNON", "KNONC"),
    "free_for": ("FRFO", "FRFNO", "FRFOB", "FRFBB"),
    "shot": ("GOAL", "BEHI", "SHOT"),
    "error": ("MADR", "MFUM", "NPER"),
}
TYPE_BY_CODE = {code: action_type for action_type, codes in ACTION_TYPES.items() for code in codes}
RESULT_BY_CODE = {
    **{code: "effective" for code in ("KKSH", "KKLO", "KKBW", "KKGKE", "KBSH", "KBLO", "KBBW", "HBEF", "HBBE")},
    **{code: "ineffective" for code in ("KKIN", "KKGKI", "KBIN", "HBIN")},
    **{code: "clanger" for code in ("KKCL", "KKGKC", "KBCL", "HBCL")},
    "GOAL": "goal", "BEHI": "behind", "SHOT": "miss",
}
SCORE_POINTS = {"GOAL": 6, "BEHI": 1, "RUSH": 1}

NUMERIC = ["x", "abs_y", "goal_distance", "goal_angle_deg", "position_carried", "period", "period_secs", "margin",
           "previous_same_team", "previous_x", "previous_seconds_ago", "second_previous_same_team"]
CATEGORICAL = ["type", "result", "previous_type", "previous_result", "second_previous_type"]

ACTIONS_SQL = """
SELECT e.match_id, e.match_trx_id, e.sequence, e.period, e.period_secs, e.person_id, e.fullname AS player,
       e.squad_name AS team, e.statistic_code AS code, e.stdx, e.stdy, d.attack_sign, m.home_squad, m.season, m.round
FROM events AS e
JOIN matches AS m USING (match_id)
LEFT JOIN attack_directions AS d ON d.match_id = e.match_id AND d.period = e.period AND d.team = e.squad_name
WHERE e.statistic_code IN ({codes}) AND e.squad_name IS NOT NULL
  AND (e.person_id IS NOT NULL OR e.statistic_code = 'RUSH') AND {where}
ORDER BY e.match_id, e.period, e.match_trx_id, e.sequence
"""


def _next_score_labels(rows: pd.DataFrame) -> pd.Series:
    """For each row, the first score among it and the next LOOKAHEAD_ACTIONS - 1 rows of the same
    quarter, as our_goal / our_behind / their_goal / their_behind / none."""
    quarter = rows.groupby(["match_id", "period"], sort=False)
    label = pd.Series("none", index=rows.index, dtype=object)
    decided = pd.Series(False, index=rows.index)
    for ahead in range(LOOKAHEAD_ACTIONS):
        points = quarter["score_points"].shift(-ahead)
        scoring_team = quarter["team"].shift(-ahead)
        scored_here = (points > 0) & ~decided
        ours = scoring_team == rows["team"]
        label[scored_here & ours & (points == 6)] = "our_goal"
        label[scored_here & ours & (points == 1)] = "our_behind"
        label[scored_here & ~ours & (points == 6)] = "their_goal"
        label[scored_here & ~ours & (points == 1)] = "their_behind"
        decided |= scored_here
    return label


def build_dataset(con, data_filter: DataFilter) -> Dataset:
    codes = ", ".join(f"'{code}'" for code in [*TYPE_BY_CODE, "RUSH"])
    where, parameters = data_filter.where_clause()
    rows = con.execute(ACTIONS_SQL.format(codes=codes, where=where), parameters).df()

    # Positions: carry the last known one forward within the quarter, then orient to the acting team.
    quarter = rows.groupby(["match_id", "period"], sort=False)
    rows["position_carried"] = rows["stdx"].isna().astype(int)
    rows["ground_x"] = quarter["stdx"].ffill()
    rows["ground_y"] = quarter["stdy"].ffill()
    sign = rows["attack_sign"].fillna(1)
    rows["x"] = rows["ground_x"] * sign
    rows["abs_y"] = rows["ground_y"].abs()

    # Scores (goals, behinds, rushed behinds credited to `team`) and the margin before each row.
    rows["score_points"] = rows["code"].map(SCORE_POINTS).fillna(0)
    home_points = rows["score_points"].where(rows["team"] == rows["home_squad"], 0)
    away_points = rows["score_points"] - home_points
    home_before = home_points.groupby(rows["match_id"]).cumsum() - home_points
    away_before = away_points.groupby(rows["match_id"]).cumsum() - away_points
    rows["margin"] = np.where(rows["team"] == rows["home_squad"], home_before - away_before, away_before - home_before)

    rows["label"] = _next_score_labels(rows)
    rows["type"] = rows["code"].map(TYPE_BY_CODE).fillna("rushed_behind")
    rows["result"] = rows["code"].map(RESULT_BY_CODE).fillna("done")

    # Context from the two previous rows of the quarter (rushed behinds included, as they reset play).
    quarter = rows.groupby(["match_id", "period"], sort=False)
    previous_team = quarter["team"].shift(1)
    rows["follows_score"] = (quarter["score_points"].shift(1).fillna(0) > 0).astype(int)
    rows["previous_same_team"] = (previous_team == rows["team"]).astype(int)
    rows["previous_type"] = quarter["type"].shift(1).fillna("quarter_start")
    rows["previous_result"] = quarter["result"].shift(1).fillna("none")
    rows["previous_x"] = quarter["ground_x"].shift(1) * sign
    rows["previous_seconds_ago"] = rows["period_secs"] - quarter["period_secs"].shift(1)
    rows["second_previous_same_team"] = (quarter["team"].shift(2) == rows["team"]).astype(int)
    rows["second_previous_type"] = quarter["type"].shift(2).fillna("quarter_start")

    to_goal = (GOAL_X - rows["x"]).clip(lower=0.1)
    rows["goal_distance"] = np.hypot(to_goal, rows["ground_y"])
    half_width = GOAL_WIDTH_M / 2
    rows["goal_angle_deg"] = np.degrees(np.abs(np.arctan2(half_width - rows["ground_y"], to_goal)
                                               - np.arctan2(-half_width - rows["ground_y"], to_goal)))

    actions = rows[rows["code"] != "RUSH"].reset_index(drop=True)
    keys = actions[["match_id", "match_trx_id", "sequence", "season", "round", "period", "period_secs", "person_id",
                    "player", "team", "type", "code", "follows_score"]]
    return Dataset(keys=keys, features=actions[NUMERIC + CATEGORICAL], labels=actions["label"],
                   numeric_features=NUMERIC, categorical_features=CATEGORICAL)


def make_estimator(dataset: Dataset):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier

    features = ColumnTransformer(
        [("numeric", "passthrough", NUMERIC),
         ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=100), CATEGORICAL)]
    )
    booster = XGBClassifier(
        objective="multi:softprob", n_estimators=250, max_depth=6, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=20, tree_method="hist", eval_metric="mlogloss", n_jobs=4,
    )
    return Pipeline([("features", features), ("model", booster)])


def make_baseline(dataset: Dataset):
    """Multinomial logistic regression on position (x, distance and angle to goal) and action type."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    position = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    features = ColumnTransformer(
        [("position", position, ["x", "goal_distance", "goal_angle_deg"]),
         ("type", OneHotEncoder(handle_unknown="ignore"), ["type"])]
    )
    return Pipeline([("features", features), ("model", LogisticRegression(max_iter=500))])


def state_value(probabilities: pd.DataFrame) -> pd.Series:
    return (6 * probabilities["our_goal"] + probabilities["our_behind"]
            - 6 * probabilities["their_goal"] - probabilities["their_behind"])


def rate_actions(scored: pd.DataFrame) -> pd.DataFrame:
    """Add `rating`: the change in state value each action caused, from the acting team's view."""
    scored = scored.sort_values(["match_id", "period", "match_trx_id", "sequence"]).copy()
    quarter = scored.groupby(["match_id", "period"], sort=False)
    previous_value = quarter["state_value"].shift(1).fillna(0.0)
    previous_team = quarter["team"].shift(1)
    previous_from_our_side = np.where(previous_team == scored["team"], previous_value, -previous_value)
    previous_from_our_side = np.where(scored["follows_score"] == 1, 0.0, previous_from_our_side)
    scored["rating"] = scored["state_value"] - previous_from_our_side
    return scored


def summarise_ratings(scored: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Summed and per-game ratings per group, with the action types that contributed most."""
    by_type = scored.pivot_table(index=by, columns="type", values="rating", aggfunc="sum", fill_value=0.0)
    top_types = by_type.apply(lambda row: ", ".join(f"{t} {row[t]:+.1f}" for t in row.abs().nlargest(3).index), axis=1)
    summary = scored.groupby(by, dropna=False).agg(
        games=("match_id", "nunique"), actions=("rating", "size"), rating=("rating", "sum")
    )
    summary["rating_per_game"] = summary["rating"] / summary["games"]
    summary["biggest_contributions"] = top_types
    return summary.reset_index().round(2).sort_values("rating", ascending=False)


SPEC = ModelSpec(
    name="action_value",
    description=(
        "What each on-ball action is worth in points (VAEP for AFL): the change in expected points of the next "
        "score within 10 actions, from the acting team's side. Summed per player as a rating."
    ),
    unit="action",
    classes=("our_goal", "our_behind", "their_goal", "their_behind", "none"),
    build_dataset=build_dataset,
    make_estimator=make_estimator,
    make_baseline=make_baseline,
    baseline_description="multinomial logistic regression on x, distance and angle to goal, and action type",
    value_from_probabilities=state_value,
    value_name="state_value",
    class_values={"our_goal": 6.0, "our_behind": 1.0, "their_goal": -6.0, "their_behind": -1.0, "none": 0.0},
    rate=rate_actions,
    summarise=summarise_ratings,
)
