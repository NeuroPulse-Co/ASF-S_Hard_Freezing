"""
recovery.py – recovering task t's accuracy after its unit selection, as named tiers.

Adapted from the W2 recovery tiers (ASF-S@20147c2:afcprune/afcprune/recovery.py) to one task of a sequence.
In every tier the gates are own.mask(t): the units task t keeps plus the consolidated units of earlier tasks.

  R0        nothing: the selected network as it is
  R1        strict head-only: only head t trains (gradient descent, every BatchNorm in eval mode). This is the
            ASF-S claim under test: "pruned layers frozen, only the output layer re-trained"
  R1_ridge  strict head-only in closed form: head t refit by ridge regression on centred one-hot labels,
            λ chosen on validation accuracy
  R2        R1 after re-estimating the BatchNorm running statistics of task t's new units (forward passes only)
  R3        retrain task t's new units and head t (consolidated units stay frozen); PackNet-style retraining

Gradient tiers use Adam without weight decay and early stopping on validation accuracy (the W1 fine-tuning
recipe). Returned dict: tier, epochs, samples seen, seconds, best validation accuracy.
"""

import time

import numpy as np
import torch
import torch.nn as nn

from .protect import HardFreeze
from .train import evaluate, fit

TIERS = ("R0", "R1", "R1_ridge", "R2", "R3")


# ── features at the head input ─────────────────────────────────

@torch.no_grad()
def head_features(net, task, loader, max_batches=None):
    """(features (N, D) float64, labels (N,)) at the input of head `task`, eval mode."""
    was = net.training
    net.eval()
    feats, ys = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        feats.append(net.features(x).double()); ys.append(y)
    net.train(was)
    return torch.cat(feats), torch.cat(ys)


def _solve_shifted(G, B, shifts):
    """
    [(G + s·I)⁻¹ B for s in shifts] for a symmetric positive semi-definite G, from one eigendecomposition.
    eigh can fail to converge when most eigenvalues are exactly 0, i.e. when most units feeding the head are inactive.
    Only then is every shifted system, which is well conditioned, solved on its own.
    """
    try:
        evals, Q = torch.linalg.eigh(G)
    except torch.linalg.LinAlgError:
        if not bool(torch.isfinite(G).all()):               # a broken network, not a numerical accident
            raise
        eye = torch.eye(len(G), dtype=G.dtype, device=G.device)
        return [torch.linalg.solve(G + s * eye, B) for s in shifts]
    QtB = Q.T @ B
    return [Q @ (QtB / (evals.clamp_min(0) + s)[:, None]) for s in shifts]


@torch.no_grad()
def ridge_fit(X, y, n_classes, lambdas, Xv, yv):
    """
    Closed-form ridge from features to centred one-hot targets, every λ in one factorisation.
        min_{W,b} ||X W + b − T||² + λ·s̄·||W||²,   s̄ = trace(XcᵀXc)/D (so λ does not depend on feature scale)
    Uses the dual form when N < D (Conv2Net's head reads 16384 features). Returns (W (D, C), b (C,), λ, val acc,
    {λ: val acc}). Ties go to the larger λ.
    """
    N, D = X.shape
    T = torch.nn.functional.one_hot(y, n_classes).double() - 1.0 / n_classes
    mu, tbar = X.mean(0), T.mean(0)
    Xc, Tc = X - mu, T - tbar
    scale = float((Xc * Xc).sum()) / D + 1e-12
    shifts = [lam * scale for lam in lambdas]
    if N < D:
        results = [Xc.T @ alpha for alpha in _solve_shifted(Xc @ Xc.T, Tc, shifts)]
    else:
        results = _solve_shifted(Xc.T @ Xc, Xc.T @ Tc, shifts)
    accs = []
    for W in results:
        b = tbar - mu @ W
        accs.append(100.0 * float(((Xv @ W + b).argmax(1) == yv).double().mean()))
    j = max(range(len(lambdas)), key=lambda k: (accs[k], lambdas[k]))
    W = results[j]
    return W, tbar - mu @ W, lambdas[j], accs[j], dict(zip(lambdas, accs))


def ridge_probe(net, task, gates, train_loader, val_loader, n_classes, lambdas, max_batches=None):
    """Validation accuracy of the best ridge head on features computed with `gates`. The net is not changed."""
    old = net.gates()
    net.set_gates(gates)
    try:
        X, y = head_features(net, task, train_loader, max_batches)
        Xv, yv = head_features(net, task, val_loader)
        return ridge_fit(X, y, n_classes, lambdas, Xv, yv)[3]
    finally:
        net.set_gates(old)


# ── BatchNorm recalibration of selected channels ───────────────

@torch.no_grad()
def bn_recalibrate(net, task, units, loader, n_batches):
    """
    Re-estimate the running statistics of the BatchNorm channels of `units` (bool per layer) as a cumulative
    average over n_batches batches; every other channel is temporarily frozen and keeps its statistics.
    """
    saved = {}
    for s in net.UNIT_LAYERS:
        if s.bn is None:
            continue
        bn = getattr(net, s.bn)
        saved[s.bn] = (bn.frozen.clone(), bn.momentum, bn.num_batches_tracked.clone())
        sel = torch.as_tensor(np.asarray(units[s.name]), device=bn.frozen.device)
        bn.running_mean[sel] = 0.0
        bn.running_var[sel] = 1.0
        bn.frozen.copy_(~sel)
        bn.momentum = None
        bn.num_batches_tracked.zero_()
    net.eval()
    for m in net.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.train()
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        net(x, task)
    for s in net.UNIT_LAYERS:
        if s.bn is None:
            continue
        bn = getattr(net, s.bn)
        frozen, mom, nbt = saved[s.bn]
        bn.frozen.copy_(frozen); bn.momentum = mom; bn.num_batches_tracked.copy_(nbt)
    net.eval()


# ── the tiers ──────────────────────────────────────────────────

def _head_only(net, task, loaders, cfg, log):
    head = net.head(task)
    req = {p: p.requires_grad for p in net.parameters()}
    for p in net.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    try:
        opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
        best, hist, seen = fit(net, task, loaders["train"], loaders["val"], opt, cfg["max_epochs"], cfg["patience"],
                               monitor="val_acc", log=log, bn_eval=True, max_batches=cfg.get("max_batches"))
    finally:
        for p, r in req.items():
            p.requires_grad_(r)
    return dict(epochs=len(hist), samples=seen, best_val_acc=best["val_acc"] if best else None)


def recover(tier, net, own, task, loaders, cfg, log=print):
    """
    tier ∈ TIERS. own: Ownership after task `task` was assigned its units. loaders: {"train" (augmented),
    "train_plain" (no augmentation), "val"}. cfg: the recovery section of the run config.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown recovery tier {tier!r}; choose from {TIERS}")
    t0 = time.time()
    net.set_gates(own.mask(task))
    out = dict(tier=tier, epochs=0, samples=0)
    if tier == "R0":
        pass
    elif tier in ("R1", "R2"):
        if tier == "R2":
            bn_recalibrate(net, task, own.owned_by(task), loaders["train_plain"], cfg.get("bn_batches", 50))
        out.update(_head_only(net, task, loaders, cfg, log))
    elif tier == "R1_ridge":
        X, y = head_features(net, task, loaders["train_plain"], cfg.get("ridge_batches"))
        Xv, yv = head_features(net, task, loaders["val"])
        head = net.head(task)
        W, b, lam, acc, per = ridge_fit(X, y, head.out_features, cfg.get("lambdas", [1e-3, 1e-2, 1e-1, 1, 10]),
                                        Xv, yv)
        with torch.no_grad():
            head.weight.copy_(W.T.to(head.weight))
            head.bias.copy_(b.to(head.bias))
        out.update(samples=len(y), best_val_acc=acc, ridge_lambda=lam)
    elif tier == "R3":
        frozen = {n: (o > 0) & (o < task) for n, o in own.owner.items()}
        prot = HardFreeze(net, frozen)
        params = [p for n, p in net.named_parameters() if not n.startswith("heads.")] + \
            list(net.head(task).parameters())
        opt = torch.optim.Adam(params, lr=cfg["lr"])
        best, hist, seen = fit(net, task, loaders["train"], loaders["val"], opt, cfg["max_epochs"], cfg["patience"],
                               monitor="val_acc", protector=prot, log=log, max_batches=cfg.get("max_batches"))
        out.update(epochs=len(hist), samples=seen, best_val_acc=best["val_acc"] if best else None,
                   frozen_drift=prot.max_drift())
        net.set_bn_frozen(own.consolidated())
    out["val_acc"] = evaluate(net, task, loaders["val"])[1]
    out["seconds"] = time.time() - t0
    return out
