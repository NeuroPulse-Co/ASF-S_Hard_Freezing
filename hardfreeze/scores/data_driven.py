"""
data_driven.py – activation-based unit-importance baselines (higher = keep).

Each unit's pre-activation z is captured with a forward hook on its BatchNorm (conv layers) or on the layer
itself (FC unit layers without BatchNorm); its activation is a = ReLU(z). The view is in eval mode (BatchNorm
uses running statistics, dropout off) and is never modified. Ported from ASF-S@20147c2:afcprune/afcprune/
scores/data_driven.py and generalised to FC unit layers.

  taylor     first-order Taylor (Molchanov et al. 2017/2019): per sample |Σ_positions a · ∂L/∂a| with L the
             cross-entropy of head ctx.task, averaged over samples. a · ∂L/∂z = a · ∂L/∂a because a = 0
             wherever z ≤ 0.
  act_mean   mean activation a over samples and positions
"""

import copy

import torch
import torch.nn.functional as F

from . import register


def _hooked_copy(view, device, keep_grad):
    m = copy.deepcopy(view).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    store, hooks = {}, []
    for s in m.UNIT_LAYERS:
        mod = getattr(m, s.bn) if s.bn is not None else getattr(m, s.name)

        def hook(_mod, _inp, out, name=s.name):
            if keep_grad:
                out.retain_grad()
            store[name] = out
        hooks.append(mod.register_forward_hook(hook))
    return m, store


def _batches(ctx, limit=None):
    if ctx.calib is None:
        raise ValueError("this scorer needs ctx.calib (an iterable of (x, y) batches)")
    for i, (x, y) in enumerate(ctx.calib):
        if limit is not None and i >= limit:
            break
        yield x, y


def _per_unit(t):
    """(B, N, H, W) or (B, N) → (B, N) summed over positions."""
    return t.sum((2, 3)) if t.dim() == 4 else t


@register("taylor")
def taylor(view, ctx):
    torch.manual_seed(ctx.seed)
    m, store = _hooked_copy(view, ctx.device, keep_grad=True)
    tot, n = {}, 0
    for x, y in _batches(ctx, ctx.extra.get("taylor_batches")):
        x, y = x.to(ctx.device).requires_grad_(True), y.to(ctx.device)   # input grad so hooked outputs need grad
        loss = F.cross_entropy(m(x, ctx.task), y, reduction="sum")
        loss.backward()
        for name, z in store.items():
            s = _per_unit(F.relu(z) * z.grad).abs().sum(0).detach().double().cpu()
            tot[name] = tot.get(name, 0) + s
        n += len(y)
    return {name: (v / n).numpy() for name, v in tot.items()}


@register("act_mean")
@torch.no_grad()
def act_mean(view, ctx):
    m, store = _hooked_copy(view, ctx.device, keep_grad=False)
    tot, n = {}, 0
    for x, _ in _batches(ctx, ctx.extra.get("act_batches")):
        m(x.to(ctx.device), ctx.task)
        for name, z in store.items():
            a = F.relu(z).double()
            tot[name] = tot.get(name, 0) + (a.mean((2, 3)) if a.dim() == 4 else a).sum(0).cpu()
        n += len(x)
    return {name: (v / n).numpy() for name, v in tot.items()}
