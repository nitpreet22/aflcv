"""The models footylab can train, by name."""

from __future__ import annotations

from footylab.models import action_value, chain_outcome, xscore
from footylab.models.spec import ModelSpec

MODELS: dict[str, ModelSpec] = {spec.name: spec for spec in [xscore.SPEC, chain_outcome.SPEC, action_value.SPEC]}


def get_model(name: str) -> ModelSpec:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Valid: {', '.join(MODELS)}")
    return MODELS[name]
