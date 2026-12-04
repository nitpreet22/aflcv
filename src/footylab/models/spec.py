"""The shape every model follows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import duckdb
import pandas as pd


@dataclass
class DataFilter:
    """Which matches a dataset covers. Unset fields don't filter."""

    match_id: int | None = None
    season: int | None = None

    def where_clause(self, match_column: str = "e.match_id", season_column: str = "e.season_id") -> tuple[str, list]:
        conditions, parameters = [], []
        if self.match_id is not None:
            conditions.append(f"{match_column} = ?")
            parameters.append(self.match_id)
        if self.season is not None:
            conditions.append(f"{season_column} = ?")
            parameters.append(self.season)
        return (" AND ".join(conditions) or "TRUE"), parameters


@dataclass
class Dataset:
    """One row per unit (e.g. shot): identifying keys, features, and the label (None when unknown)."""

    keys: pd.DataFrame  # match_id, match_trx_id and readable context (player, team, ...)
    features: pd.DataFrame
    labels: pd.Series | None
    numeric_features: list[str]
    categorical_features: list[str]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    unit: str  # what one row is, e.g. "shot"
    classes: tuple[str, ...]  # label values in the order the probabilities are reported
    build_dataset: Callable[[duckdb.DuckDBPyConnection, DataFilter], Dataset]
    make_estimator: Callable[[Dataset], object]  # an unfitted sklearn-compatible classifier
    make_baseline: Callable[[Dataset], object]
    baseline_description: str
    # Turns class probabilities into the model's headline value, e.g. expected points.
    value_from_probabilities: Callable[[pd.DataFrame], pd.Series]
    value_name: str
    # Points (or other units) each class is worth, for checking value totals against actual totals.
    class_values: dict[str, float] = field(default_factory=dict)
    # Optional step after prediction that adds columns computed across rows (e.g. action ratings).
    rate: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    # Optional per-group summary replacing "predicted vs actual" (e.g. summed ratings per player).
    summarise: Callable[[pd.DataFrame, list[str]], pd.DataFrame] | None = None
