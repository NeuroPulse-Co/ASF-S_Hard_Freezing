"""
protect.py – keeping consolidated units fixed while later tasks train.

Zeroing gradients is not enough with torch.optim.Adam(weight_decay=λ): Adam adds λ·w to the gradient inside
step(), so a "frozen" weight with zero gradient still moves (and Adam's moments keep it moving). HardFreeze
therefore does both:
  before_step()  zero the gradient of every frozen entry (keeps Adam's moments clean),
  after_step()   copy the frozen entries back from a snapshot taken when the protector was armed.
Frozen entries are whole units: the unit's weight row (all its incoming entries), its bias, and its BatchNorm
affine parameters. BatchNorm running statistics are protected by OwnedBatchNorm2d.frozen (set here too).

Protector is the interface a soft-consolidation method (workstream W4) would implement instead.
"""

import hashlib

import numpy as np
import torch


class Protector:
    def before_step(self):
        pass

    def after_step(self):
        pass


class NoProtection(Protector):
    pass


class HardFreeze(Protector):
    def __init__(self, net, frozen_units):
        """frozen_units: {layer: bool array}; every listed unit is frozen (weights, bias, BatchNorm)."""
        self.net = net
        self.frozen_units = {n: np.asarray(v, bool).copy() for n, v in frozen_units.items()}
        net.set_bn_frozen(self.frozen_units)
        self.entries = []          # (param, bool mask broadcastable over the param, snapshot)
        with torch.no_grad():
            for s in net.UNIT_LAYERS:
                rows = torch.as_tensor(self.frozen_units[s.name], device=getattr(net, s.name).weight.device)
                if not bool(rows.any()):
                    continue
                mod = getattr(net, s.name)
                params = [mod.weight] + ([mod.bias] if mod.bias is not None else [])
                if s.bn is not None:
                    bn = getattr(net, s.bn)
                    params += [bn.weight, bn.bias]
                for p in params:
                    mask = rows.view(-1, *([1] * (p.dim() - 1))).expand_as(p).clone()
                    self.entries.append((p, mask, p.detach().clone()))

    def before_step(self):
        for p, mask, _ in self.entries:
            if p.grad is not None:
                p.grad.masked_fill_(mask, 0.0)

    @torch.no_grad()
    def after_step(self):
        for p, mask, snap in self.entries:
            p.copy_(torch.where(mask, snap, p))

    @torch.no_grad()
    def max_drift(self):
        """Largest |change| of any frozen entry since the protector was armed (0.0 when intact)."""
        worst = 0.0
        for p, mask, snap in self.entries:
            if bool(mask.any()):
                worst = max(worst, float((p - snap).abs()[mask].max()))
        return worst


@torch.no_grad()
def digest(net, units):
    """SHA-256 over the weights, biases, BatchNorm affine parameters and running statistics of the given units
    (bool per layer). Equal digests before and after training a later task prove the units did not change."""
    h = hashlib.sha256()
    for s in net.UNIT_LAYERS:
        idx = torch.as_tensor(np.flatnonzero(units[s.name]), dtype=torch.long)
        if len(idx) == 0:
            continue
        mod = getattr(net, s.name)
        tensors = [mod.weight, mod.bias] if mod.bias is not None else [mod.weight]
        if s.bn is not None:
            bn = getattr(net, s.bn)
            tensors += [bn.weight, bn.bias, bn.running_mean, bn.running_var]
        for t in tensors:
            h.update(t.detach().cpu()[idx].contiguous().numpy().tobytes())
    return h.hexdigest()
