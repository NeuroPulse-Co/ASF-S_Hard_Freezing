"""
metrics.py – continual-learning metrics, parameter and FLOP counts.

Accuracy matrix A[i, j]: accuracy on task j after training through task i (j ≤ i), 1-based tasks, NaN above
the diagonal. Following the continual-learning survey (Wang et al. 2024, Eq. 1, 5, 7):
  ACC  = mean_j A[T, j]
  BWT  = mean_{j<T} (A[T, j] − A[j, j])          exactly 0 for strict hard freezing (a check of the code)
  FWT  = mean_{j≥2} (A[j, j] − ã_j)              ã_j: the same pipeline trained on task j alone (reference runs)

FLOPs = 2 × multiply–accumulates of the Conv2d and Linear layers for one input (bias, BatchNorm, ReLU and pooling
are not counted), measured with forward hooks on a compact view.
"""

import numpy as np
import torch
import torch.nn as nn


def acc(A):
    A = np.asarray(A, float)
    return float(np.nanmean(A[-1]))


def bwt(A):
    A = np.asarray(A, float)
    T = A.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([A[T - 1, j] - A[j, j] for j in range(T - 1)]))


def fwt(A, ref):
    """ref: {task (1-based): ã_j}. Uses the tasks j ≥ 2 present in ref."""
    A = np.asarray(A, float)
    vals = [A[j - 1, j - 1] - ref[j] for j in range(2, A.shape[0] + 1) if j in ref]
    return float(np.mean(vals)) if vals else float("nan")


def count_params(module):
    return int(sum(p.numel() for p in module.parameters()))


def backbone_params(net):
    return int(sum(p.numel() for n, p in net.named_parameters() if not n.startswith("heads.")))


@torch.no_grad()
def count_flops(net, task):
    """FLOPs of one forward pass of head `task` (2 × MACs of Conv2d and Linear layers)."""
    macs = [0]
    hooks = []

    def conv_hook(m, _i, out):
        macs[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, _i, out):
        macs[0] += m.in_features * m.out_features

    for mod in net.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            if any(mod is h for h in net.heads.values()) and mod is not net.head(task):
                continue
            hooks.append(mod.register_forward_hook(lin_hook))
    was = net.training
    net.eval()
    dev = next(net.parameters()).device
    try:
        net(torch.zeros((1,) + tuple(net.input_shape), device=dev), task)
    finally:
        for h in hooks:
            h.remove()
        net.train(was)
    return 2 * macs[0]


def head_flops(net, task):
    h = net.head(task)
    return 2 * h.in_features * h.out_features
