"""Train, evaluate, store and apply models; the same procedure for every ModelSpec.

Evaluation is cross-validated by match (GroupKFold): all rows from one match are in the same fold,
so the model is always scored on matches it never saw. Reported for the model and its baseline:
log loss, multiclass Brier score, and how the summed headline value (e.g. xScore) compares with
what actually happened, overall and by tenth of predicted value.

A trained model lives in <model_dir>/<name>/: model.joblib (fitted on all training rows) and
card.json (data, features, metrics, library versions). Predictions go to the table
predictions_<name>, replacing earlier predictions for the same matches.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from footylab.models.spec import DataFilter, Dataset, ModelSpec
from footylab.warehouse import MissingDataError, require_tables

DEFAULT_MODEL_DIR = Path("warehouse/models")


def _label_indices(spec: ModelSpec, labels: pd.Series) -> np.ndarray:
    lookup = {name: index for index, name in enumerate(spec.classes)}
    return labels.map(lookup).to_numpy()


def _normalised(probabilities: np.ndarray) -> np.ndarray:
    """XGBoost returns float32 probabilities whose rows can miss 1 by rounding; rescale them."""
    probabilities = probabilities.astype(float)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _probability_frame(spec: ModelSpec, probabilities: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(probabilities, columns=list(spec.classes))


def evaluate_probabilities(spec: ModelSpec, labels: pd.Series, probabilities: np.ndarray) -> dict:
    """Log loss, Brier score, and the predicted vs actual headline value (overall and by tenth)."""
    from sklearn.metrics import log_loss

    indices = _label_indices(spec, labels)
    one_hot = np.eye(len(spec.classes))[indices]
    frame = _probability_frame(spec, probabilities)
    predicted_value = spec.value_from_probabilities(frame)
    actual_value = labels.map(spec.class_values)
    deciles = pd.qcut(predicted_value.rank(method="first"), 10, labels=False)
    by_decile = (
        pd.DataFrame({"tenth": deciles + 1, "predicted": predicted_value, "actual": actual_value})
        .groupby("tenth")
        .agg(rows=("actual", "size"), mean_predicted=("predicted", "mean"), mean_actual=("actual", "mean"))
        .round(3)
        .reset_index()
    )
    return {
        "rows": len(labels),
        "log_loss": round(float(log_loss(indices, probabilities, labels=list(range(len(spec.classes))))), 4),
        "brier": round(float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))), 4),
        f"total_{spec.value_name}": round(float(predicted_value.sum()), 1),
        "total_actual": round(float(actual_value.sum()), 1),
        "by_tenth_of_prediction": by_decile.to_dict(orient="records"),
    }


def cross_validate(spec: ModelSpec, dataset: Dataset, folds: int) -> dict:
    """Out-of-fold probabilities for the model and the baseline, grouped by match."""
    from sklearn.model_selection import GroupKFold

    labels = _label_indices(spec, dataset.labels)
    groups = dataset.keys["match_id"].to_numpy()
    model_probabilities = np.zeros((len(labels), len(spec.classes)))
    baseline_probabilities = np.zeros_like(model_probabilities)
    for train_rows, test_rows in GroupKFold(n_splits=folds).split(dataset.features, labels, groups):
        for make, store in ((spec.make_estimator, model_probabilities), (spec.make_baseline, baseline_probabilities)):
            estimator = make(dataset)
            estimator.fit(dataset.features.iloc[train_rows], labels[train_rows])
            store[test_rows] = _normalised(estimator.predict_proba(dataset.features.iloc[test_rows]))
    return {
        "model": evaluate_probabilities(spec, dataset.labels, model_probabilities),
        "baseline": evaluate_probabilities(spec, dataset.labels, baseline_probabilities),
    }


def _library_versions() -> dict:
    import sklearn
    import xgboost

    return {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "duckdb": duckdb.__version__}


def _git_commit() -> str | None:
    completed = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True)
    return completed.stdout.strip() or None


def train(
    con: duckdb.DuckDBPyConnection, spec: ModelSpec, data_filter: DataFilter, *, folds: int = 5,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict:
    """Cross-validate, fit on all rows, save model and card; returns the card."""
    import joblib

    require_tables(con, "events")
    dataset = spec.build_dataset(con, data_filter)
    match_count = dataset.keys["match_id"].nunique()
    if match_count < folds:
        raise ValueError(f"Only {match_count} match(es) in the training data; need at least {folds} for {folds}-fold CV")
    metrics = cross_validate(spec, dataset, folds)

    final = spec.make_estimator(dataset)
    final.fit(dataset.features, _label_indices(spec, dataset.labels))
    target_dir = model_dir / spec.name
    target_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, target_dir / "model.joblib")

    card = {
        "model": spec.name,
        "description": spec.description,
        "unit": spec.unit,
        "classes": list(spec.classes),
        "trained_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "code_commit": _git_commit(),
        "training_data": {
            "filter": vars(data_filter),
            "rows": len(dataset.labels),
            "matches": int(match_count),
            "label_counts": dataset.labels.value_counts().to_dict(),
        },
        "features": {"numeric": dataset.numeric_features, "categorical": dataset.categorical_features},
        "evaluation": {"method": f"{folds}-fold cross-validation grouped by match", **metrics},
        "baseline": spec.baseline_description,
        "libraries": _library_versions(),
    }
    (target_dir / "card.json").write_text(json.dumps(card, indent=2, default=str))
    return card


def load_card(spec: ModelSpec, model_dir: Path = DEFAULT_MODEL_DIR) -> dict:
    card_path = model_dir / spec.name / "card.json"
    if not card_path.exists():
        raise MissingDataError(f"Model '{spec.name}' isn't trained; run `footylab models train {spec.name}`.")
    return json.loads(card_path.read_text())


def predict(
    con: duckdb.DuckDBPyConnection, spec: ModelSpec, data_filter: DataFilter, *, model_dir: Path = DEFAULT_MODEL_DIR,
) -> pd.DataFrame:
    """Score every row matching the filter and store it in predictions_<name>; returns the scored rows."""
    import joblib

    load_card(spec, model_dir)  # clear error when untrained
    model = joblib.load(model_dir / spec.name / "model.joblib")
    dataset = spec.build_dataset(con, data_filter)
    if dataset.features.empty:
        return pd.DataFrame()
    probabilities = _probability_frame(spec, _normalised(model.predict_proba(dataset.features)))
    scored = pd.concat([dataset.keys.reset_index(drop=True), probabilities.add_prefix("p_")], axis=1)
    scored[spec.value_name] = spec.value_from_probabilities(probabilities).to_numpy()
    if dataset.labels is not None:
        scored["actual_value"] = dataset.labels.map(spec.class_values).to_numpy()
    if spec.rate is not None:
        scored = spec.rate(scored)

    table = f"predictions_{spec.name}"
    con.register("scored_rows", scored)
    con.execute(f"CREATE TABLE IF NOT EXISTS {table} AS SELECT * FROM scored_rows WHERE FALSE")
    con.execute(f"DELETE FROM {table} WHERE match_id IN (SELECT DISTINCT match_id FROM scored_rows)")
    con.execute(f"INSERT INTO {table} SELECT * FROM scored_rows")
    con.unregister("scored_rows")
    return scored


def summarise_by(scored: pd.DataFrame, spec: ModelSpec, by: list[str], limit: int | None) -> list[dict]:
    """Rows, predicted value and actual value per group, sorted by predicted value (or the model's own
    summary, e.g. summed action ratings)."""
    if spec.summarise is not None:
        summary = spec.summarise(scored, by)
        return summary.head(limit).to_dict(orient="records") if limit else summary.to_dict(orient="records")
    summary = (
        scored.groupby(by, dropna=False)
        .agg(rows=(spec.value_name, "size"), predicted=(spec.value_name, "sum"), actual=("actual_value", "sum"))
        .reset_index()
    )
    summary["actual_minus_predicted"] = summary["actual"] - summary["predicted"]
    summary = summary.round(2).sort_values("predicted", ascending=False)
    summary = summary.rename(columns={"rows": f"{spec.unit}s", "predicted": spec.value_name})
    return summary.head(limit).to_dict(orient="records") if limit else summary.to_dict(orient="records")
