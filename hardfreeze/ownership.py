"""
ownership.py – who owns which unit, and the strict hard-freezing rules that follow from it.

owner[layer][unit] ∈ {FREE = 0, 1, …, T}. Task masks are nested: the units task t uses are owner ∈ [1, t], so one
small integer vector per layer stores every task's mask (no per-task mask files, no compression needed).

Strict semantics (docs/design.md):
  * a consolidated unit j (owner s) keeps its incoming weights, bias and BatchNorm fixed forever;
  * it reads only units with owner in [1, s]: its weights from FREE units and from units of later tasks are 0
    (zero_back_edges enforces this at consolidation; check_strict verifies it);
  * head t reads only units with owner in [1, t].
So a frozen unit computes a fixed function of the input, and earlier tasks are unaffected by later ones
(backward transfer is exactly 0).
"""

import numpy as np
import torch
import torch.nn as nn

from .models import default_bound, input_index, in_positions

FREE = 0


class Ownership:
    def __init__(self, sizes):
        self.owner = {n: np.zeros(int(k), dtype=np.int16) for n, k in sizes.items()}

    @classmethod
    def from_net(cls, net):
        return cls(net.sizes())

    # ── masks ──────────────────────────────────────────────────
    def mask(self, t):
        """Units task t uses at inference: owner in [1, t]."""
        return {n: (o > 0) & (o <= t) for n, o in self.owner.items()}

    def consolidated(self):
        return {n: o > 0 for n, o in self.owner.items()}

    def free(self):
        return {n: o == FREE for n, o in self.owner.items()}

    def owned_by(self, t):
        return {n: o == t for n, o in self.owner.items()}

    def all_units(self):
        return {n: np.ones(len(o), bool) for n, o in self.owner.items()}

    def last_task(self):
        """The latest task that owns units (0 when nothing is consolidated). Heads of later tasks are still
        training and may read free units."""
        return int(max((int(o.max()) for o in self.owner.values() if len(o)), default=0))

    # ── updates ────────────────────────────────────────────────
    def assign(self, t, keep):
        """Give the units in keep (bool per layer) to task t. They must all be free."""
        for n, k in keep.items():
            k = np.asarray(k, bool)
            taken = k & (self.owner[n] != FREE)
            if taken.any():
                raise ValueError(f"{n}: units {np.flatnonzero(taken).tolist()} are not free")
            self.owner[n][k] = t

    # ── summaries / persistence ───────────────────────────────
    def counts(self):
        """{layer: {"free": n, "1": n1, "2": n2, ...}}."""
        out = {}
        for n, o in self.owner.items():
            vals, cnt = np.unique(o, return_counts=True)
            out[n] = {("free" if v == FREE else str(int(v))): int(c) for v, c in zip(vals, cnt)}
        return out

    def state_dict(self):
        return {n: o.tolist() for n, o in self.owner.items()}

    @classmethod
    def from_state_dict(cls, d):
        own = cls({n: len(v) for n, v in d.items()})
        for n, v in d.items():
            own.owner[n] = np.asarray(v, dtype=np.int16)
        return own


# ── strict structure ────────────────────────────────────────────

def _forbidden(owner_rows, owner_cols):
    """bool (rows, cols): row unit j (owner o_j > 0) may not read column unit i if i is FREE or o_i > o_j."""
    r = owner_rows[:, None].astype(np.int64)
    c = owner_cols[None, :].astype(np.int64)
    return (r > 0) & ((c == FREE) | (c > r))


def _expand_cols(net, name, forb):
    """Expand a (rows, prev units) mask to the input dimension of layer `name` (or "head")."""
    hw = in_positions(net, name)
    return np.repeat(forb, hw, axis=1) if hw > 1 else forb


@torch.no_grad()
def zero_back_edges(net, own):
    """Zero every weight from a unit to a consolidated unit (or head) that may not read it. Function-preserving
    for every finished task, because the source units are gated off whenever the reader's task runs."""
    names = net.unit_names()
    for i, name in enumerate(names[1:], start=1):
        prev = names[i - 1]
        forb = _expand_cols(net, name, _forbidden(own.owner[name], own.owner[prev]))
        W = getattr(net, name).weight
        m = torch.as_tensor(forb, device=W.device)
        if W.dim() == 4:
            W[m] = 0.0                       # (out, in) mask indexes the first two dims
        else:
            W[m] = 0.0
    last = names[-1]
    for t_str, head in net.heads.items():
        t = int(t_str)
        if t > own.last_task():                 # an unfinished task's head may read free units
            continue
        forb = (own.owner[last] == FREE) | (own.owner[last] > t)
        cols = input_index(net, "head", np.flatnonzero(forb))
        head.weight[:, torch.as_tensor(cols, dtype=torch.long, device=head.weight.device)] = 0.0


@torch.no_grad()
def check_strict(net, own):
    """Largest |weight| on an edge the strict rule forbids (0.0 when the structure is clean)."""
    worst = 0.0
    names = net.unit_names()
    for i, name in enumerate(names[1:], start=1):
        forb = _expand_cols(net, name, _forbidden(own.owner[name], own.owner[names[i - 1]]))
        W = getattr(net, name).weight.detach()
        m = torch.as_tensor(forb, device=W.device)
        if m.any():
            worst = max(worst, float(W[m].abs().max()))
    last = names[-1]
    for t_str, head in net.heads.items():
        if int(t_str) > own.last_task():
            continue
        forb = (own.owner[last] == FREE) | (own.owner[last] > int(t_str))
        cols = input_index(net, "head", np.flatnonzero(forb))
        if len(cols):
            worst = max(worst, float(head.weight.detach()[:, torch.as_tensor(cols, dtype=torch.long,
                                                                              device=head.weight.device)].abs().max()))
    return worst


@torch.no_grad()
def reinit_free(net, own, generator=None):
    """
    Re-initialise every free unit: its incoming weights and bias with PyTorch's default distribution,
    its BatchNorm to γ=1, β=0, μ=0, σ²=1. Columns of consolidated rows are not touched.
    """
    for s in net.UNIT_LAYERS:
        idx = np.flatnonzero(own.owner[s.name] == FREE)
        if len(idx) == 0:
            continue
        mod = getattr(net, s.name)
        b = default_bound(mod)
        rows = torch.as_tensor(idx, dtype=torch.long, device=mod.weight.device)
        shape = (len(idx),) + tuple(mod.weight.shape[1:])
        mod.weight[rows] = (torch.rand(shape, generator=generator) * 2 * b - b).to(mod.weight)
        if mod.bias is not None:
            mod.bias[rows] = (torch.rand(len(idx), generator=generator) * 2 * b - b).to(mod.bias)
        if s.bn is not None:
            bn = getattr(net, s.bn)
            bn.weight[rows] = 1.0
            bn.bias[rows] = 0.0
            bn.running_mean[rows] = 0.0
            bn.running_var[rows] = 1.0


# ── parameter accounting ────────────────────────────────────────

def unit_params(net, owner):
    """
    {layer: (N,) int}: parameters each unit owns under the strict rule, given an owner dict.
    Unit j of layer ℓ owns its incoming entries from the units it may read (owner in [1, o_j]; every unit of
    the previous layer for the first layer, whose input is the image), times the kernel size, plus its bias
    and two BatchNorm affine parameters. For free units (o_j = 0) the count assumes they may read every
    consolidated unit, which is what a free unit trains on.
    """
    out = {}
    names = net.unit_names()
    for i, s in enumerate(net.UNIT_LAYERS):
        mod = getattr(net, s.name)
        o = owner[s.name].astype(np.int64)
        extra = (1 if mod.bias is not None else 0) + (2 if s.bn is not None else 0)
        if i == 0:
            out[s.name] = np.full(len(o), mod.weight[0].numel() + extra, dtype=np.int64)
            continue
        po = owner[names[i - 1]].astype(np.int64)
        per_prev = (mod.weight[0, 0].numel() if isinstance(mod, nn.Conv2d) else in_positions(net, s.name))
        readable = np.where(o[:, None] > 0, (po[None, :] > 0) & (po[None, :] <= o[:, None]), po[None, :] > 0)
        if i > 0 and (o == FREE).any():
            # a free unit also reads other free units while it trains
            readable[o == FREE] = True
        out[s.name] = readable.sum(1) * per_prev + extra
    return out


def capacity(net, own):
    """
    Per layer: units owned per task and free; parameters owned per task (strict rule) and the layer's total
    (all units, all edges). Heads are reported separately: they are per-task by construction.
    """
    up = unit_params(net, own.owner)
    rows = []
    for n, o in own.owner.items():
        total = int(sum(p.numel() for p in getattr(net, n).parameters()))
        spec = net.spec(n)
        if spec.bn is not None:
            total += 2 * net.widths[n]
        rows.append(dict(layer=n, units=len(o), free=int((o == FREE).sum()),
                         used_units=int((o > 0).sum()),
                         used_params=int(up[n][o > 0].sum()), total_params=total,
                         per_task_units={str(int(t)): int((o == t).sum()) for t in np.unique(o) if t > 0}))
    return rows
