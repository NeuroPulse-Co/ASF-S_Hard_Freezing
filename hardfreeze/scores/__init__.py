"""
scores – unit-importance criteria. Every scorer has the same signature:

    scorer(view, ctx) -> {layer: np.ndarray (units in the view,) float}     # higher = more important = keep

`view` is a compact task model (view.extract) in eval mode, holding the consolidated and free units and the
head of the task being scored (ctx.task). Scores are raw: the harness restricts them to free units and, where a
threshold is used, min–max normalises them over the free units of each layer. Scorers must not modify the view
and must be deterministic given ctx.seed.

The registry follows ASF-S@20147c2:afcprune/afcprune/scores (W2), generalised from conv-only CONV_SEQ to the
UNIT_LAYERS of models.py so that FC unit layers (LeNet fc1/fc2, Conv6Net fc1) are scored too.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

REGISTRY: dict = {}


@dataclass
class ScoreContext:
    task: Any = None                     # head key of the task being scored
    device: Any = "cpu"
    calib: Optional[Iterable] = None     # normalised (x, y) batches from the task's train split, no augmentation
    pg: Optional[Iterable] = None        # normalised (x, y) batches of the PG set (the task's validation split)
    seed: int = 42
    pgi: dict = field(default_factory=dict)   # kwargs for asfs.pipeline.contrast_from_acts
    info: dict = field(default_factory=dict)  # diagnostics written by scorers (logged by the loop)
    extra: dict = field(default_factory=dict)


def register(name: str) -> Callable:
    def deco(fn):
        if name in REGISTRY:
            raise KeyError(f"scorer {name!r} registered twice")
        REGISTRY[name] = fn
        return fn
    return deco


def get(name: str) -> Callable:
    _load_all()
    if name not in REGISTRY:
        raise KeyError(f"unknown scorer {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]


def names():
    _load_all()
    return sorted(REGISTRY)


def _load_all():
    from . import data_driven, pgi, weight  # noqa: F401  (each module registers on import)
