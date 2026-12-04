"""Chain outcome: how a possession chain ends, predicted from how and where it starts.

Classes: goal, behind, turnover, stoppage, end_of_quarter (see footylab.derive for the mapping from
exported end states). The headline value is expected chain points for the team in possession,
6 P(goal) + P(behind): what a centre-bounce win, an intercept mark at half-back or a kick-in is
worth on average, before anything else happens.

Chains with no team in possession (about 0.8%: stoppages where nobody won the ball before the
next ball-up) are left out. Only what is known when the chain starts is used: start state and event, position (oriented to
the chain team's attacking goal), quarter, time in the quarter, score margin, home or away.
"""

from __future__ import annotations

import pandas as pd

from footylab.models.spec import DataFilter, Dataset, ModelSpec

CHAINS_SQL = """
SELECT c.match_id, c.chain_id, m.season, m.round, c.team, c.opponent, c.period, c.start_secs, c.initial_state,
       c.initial_code, c.start_zone, c.start_x, c.start_y, c.margin_at_start, c.is_home, c.outcome, c.points
FROM chains AS c JOIN matches AS m USING (match_id)
WHERE c.outcome <> 'other' AND c.team IS NOT NULL AND {where}
ORDER BY c.match_id, c.chain_id
"""

NUMERIC = ["start_x", "abs_start_y", "period", "start_secs", "margin_at_start", "is_home"]
CATEGORICAL = ["initial_state", "initial_code", "start_zone"]


def build_dataset(con, data_filter: DataFilter) -> Dataset:
    where, parameters = data_filter.where_clause(match_column="c.match_id", season_column="m.season")
    chains = con.execute(CHAINS_SQL.format(where=where), parameters).df()
    features = pd.DataFrame(
        {
            "start_x": chains["start_x"],
            "abs_start_y": chains["start_y"].abs(),
            "period": chains["period"],
            "start_secs": chains["start_secs"],
            "margin_at_start": chains["margin_at_start"],
            "is_home": chains["is_home"].astype(int),
            "initial_state": chains["initial_state"].fillna("unknown"),
            "initial_code": chains["initial_code"].fillna("unknown"),
            "start_zone": chains["start_zone"].fillna("unknown"),
        }
    )
    keys = chains[["match_id", "chain_id", "season", "round", "team", "opponent", "period", "start_secs",
                   "initial_state", "initial_code", "start_x"]]
    return Dataset(keys=keys, features=features, labels=chains["outcome"], numeric_features=NUMERIC,
                   categorical_features=CATEGORICAL)


def make_estimator(dataset: Dataset):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier

    features = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC),  # trees need no scaling; missing positions stay NaN
            ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
        ]
    )
    booster = XGBClassifier(
        objective="multi:softprob", n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=10, eval_metric="mlogloss", n_jobs=4,
    )
    return Pipeline([("features", features), ("model", booster)])


def make_baseline(dataset: Dataset):
    """Multinomial logistic regression on start state and start x (median-filled when missing)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    start_x = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    features = ColumnTransformer(
        [("start_x", start_x, ["start_x"]), ("state", OneHotEncoder(handle_unknown="ignore"), ["initial_state"])]
    )
    return Pipeline([("features", features), ("model", LogisticRegression(max_iter=2000))])


def expected_chain_points(probabilities: pd.DataFrame) -> pd.Series:
    return 6 * probabilities["goal"] + probabilities["behind"]


SPEC = ModelSpec(
    name="chain_outcome",
    description=(
        "How a possession chain ends (goal, behind, turnover, stoppage, end of quarter) from how and where it "
        "starts; expected_points = 6 P(goal) + P(behind) for the team in possession."
    ),
    unit="chain",
    classes=("goal", "behind", "turnover", "stoppage", "end_of_quarter"),
    build_dataset=build_dataset,
    make_estimator=make_estimator,
    make_baseline=make_baseline,
    baseline_description="multinomial logistic regression on start state and start x",
    value_from_probabilities=expected_chain_points,
    value_name="expected_points",
    class_values={"goal": 6.0, "behind": 1.0, "turnover": 0.0, "stoppage": 0.0, "end_of_quarter": 0.0},
)
