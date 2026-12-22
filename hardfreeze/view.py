"""
view.py – compact per-task models cut out of the supernetwork (physical structured surgery).

extract(net, keep, tasks) returns a new network of the same architecture whose unit layers contain only the
units in `keep`, with the matching input columns of the next layer and of the heads, the units' BatchNorm
channels (affine parameters, running statistics and frozen flags), and the requested heads. With
keep = own.mask(t) and tasks = [t] it is exactly the model task t runs at inference: it computes the same
function as the gated supernetwork (check_equivalence) with fewer parameters and FLOPs.

This generalises ASF-S studies/cifar10-repro/asfs/prune.py from CONV_SEQ to UNIT_LAYERS (conv and linear unit
layers, several heads). The view also records `unit_index[layer]`: the supernetwork index of each kept unit.
"""

import numpy as np
import torch

from .models import build, input_index


def _idx(mask, device):
    return torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=device)


@torch.no_grad()
def extract(net, keep, tasks=None):
    """
    keep: {layer: bool array over the supernetwork's units}. tasks: head keys to copy (default: all heads).
    Returns the compact view in eval mode, on the same device as net.
    """
    dev = next(net.parameters()).device
    tasks = list(net.heads.keys()) if tasks is None else [str(t) for t in tasks]
    widths = {n: int(np.sum(keep[n])) for n in net.unit_names()}
    if min(widths.values()) == 0:
        empty = [n for n, w in widths.items() if w == 0]
        raise ValueError(f"cannot extract a view with no units in {empty}")
    v = build(net.ARCH, widths=widths, **net.ctor_kwargs()).to(dev)

    names = net.unit_names()
    for i, s in enumerate(net.UNIT_LAYERS):
        src, dst = getattr(net, s.name), getattr(v, s.name)
        rows = _idx(keep[s.name], dev)
        W = src.weight[rows]
        if i > 0:
            cols = torch.as_tensor(input_index(net, s.name, np.flatnonzero(keep[names[i - 1]])),
                                   dtype=torch.long, device=dev)
            W = W[:, cols]
        dst.weight.copy_(W)
        if src.bias is not None:
            dst.bias.copy_(src.bias[rows])
        if s.bn is not None:
            sb, db = getattr(net, s.bn), getattr(v, s.bn)
            for name in ("weight", "bias", "running_mean", "running_var", "frozen"):
                getattr(db, name).copy_(getattr(sb, name)[rows])
            db.num_batches_tracked.copy_(sb.num_batches_tracked)

    last = names[-1]
    cols = torch.as_tensor(input_index(net, "head", np.flatnonzero(keep[last])), dtype=torch.long, device=dev)
    for t in tasks:
        h = net.heads[t]
        nh = v.add_head(t, h.out_features)
        nh.weight.copy_(h.weight[:, cols])
        nh.bias.copy_(h.bias)

    v.unit_index = {n: np.flatnonzero(keep[n]) for n in names}
    v.eval()
    return v


@torch.no_grad()
def check_equivalence(net, view, keep, task, x):
    """Max |logit difference| between the gated supernetwork and the view on input x (both in eval mode)."""
    old_gates, was_training = net.gates(), net.training
    net.eval()
    net.set_gates(keep)
    try:
        return float((net(x, task) - view(x, task)).abs().max())
    finally:
        net.set_gates(old_gates)
        net.train(was_training)


def lift(view_scores, view, sizes, fill=np.nan):
    """Map per-view-unit arrays back to supernetwork indices; units not in the view get `fill`."""
    out = {}
    for n, s in view_scores.items():
        full = np.full(sizes[n], fill, dtype=float)
        full[view.unit_index[n]] = np.asarray(s, float)
        out[n] = full
    return out
