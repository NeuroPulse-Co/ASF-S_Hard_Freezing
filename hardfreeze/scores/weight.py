"""
weight.py – data-free unit-importance baselines (higher = keep).

  l1, l2     ‖w_j‖₁, ‖w_j‖₂ of each unit's incoming weights (conv filter or FC row), as in PackNet-style
             magnitude pruning and ASF-S cifar10-repro step 8
  random     uniform noise from np.random.default_rng(ctx.seed)
  bn_gamma   |γ| of the unit's BatchNorm (network slimming criterion without sparsity training). Unit layers
             without BatchNorm (LeNet; Conv6Net fc1) fall back to l1, recorded in ctx.info["fallback"].
"""

import numpy as np

from . import register


def _rows(view, name):
    w = getattr(view, name).weight.detach().cpu().double()
    return w.reshape(w.shape[0], -1)


@register("l1")
def l1(view, ctx):
    return {n: _rows(view, n).abs().sum(1).numpy() for n in view.unit_names()}


@register("l2")
def l2(view, ctx):
    return {n: _rows(view, n).pow(2).sum(1).sqrt().numpy() for n in view.unit_names()}


@register("random")
def random(view, ctx):
    rng = np.random.default_rng(ctx.seed)
    return {n: rng.random(view.widths[n]) for n in view.unit_names()}


@register("bn_gamma")
def bn_gamma(view, ctx):
    out = {}
    for s in view.UNIT_LAYERS:
        if s.bn is None:
            out[s.name] = _rows(view, s.name).abs().sum(1).numpy()
            ctx.info.setdefault("fallback", {})[s.name] = "l1 (no BatchNorm)"
        else:
            out[s.name] = getattr(view, s.bn).weight.detach().cpu().double().abs().numpy()
    return out
