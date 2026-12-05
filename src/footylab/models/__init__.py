"""Outcome models trained on the transactions (xScore first; more follow the same shape).

Every model is a ModelSpec: how to build its dataset from the database, the main estimator, a
simple baseline it must beat, and how to summarise its predictions. `training.py` runs the same
match-grouped cross-validation, model card and prediction storage for all of them.
"""

from footylab.models.registry import MODELS, get_model

__all__ = ["MODELS", "get_model"]
