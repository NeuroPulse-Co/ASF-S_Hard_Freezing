"""
allocate.py – which free units task t keeps.

Every rule receives the scores lifted to supernetwork indices and the boolean `free` masks, and returns
keep = {layer: bool array} with keep ⊆ free. Kept units are always the highest-scoring free units, so a scorer is
fully described by its scores plus the rule.

  budget     keep round(ρ · N_ℓ) free units in each prunable layer (ρ defaults to 1/T, an equal share of every
             layer for every task). The primary rule: every scorer gets the same capacity.
  counts     keep a given number of free units per layer (regression anchors, matched counts).
  asfs_grid  the ASF-S rule (paper Eq. 14, §B.2): per-layer thresholds τ_ℓ on the min–max normalised score of
             the free units, chosen by validation accuracy of a closed-form ridge head among the candidates whose
             new parameters stay within (1 + tol) × the budget rule's. Exhaustive over the τ grid for ≤ 2 prunable
             layers; for deeper models one shared τ plus single-layer ±1-step perturbations (the restricted
             search the W1 audit recommended).

Layers not in `layers` (when given) keep all of their free units: that is how a run prunes only some layers.
"""

import itertools

import numpy as np


def normalise_free(scores, free):
    """Min–max over the free units of each layer; non-free units get NaN."""
    out = {}
    for n, s in scores.items():
        s = np.asarray(s, float)
        f = np.asarray(free[n], bool)
        z = np.full(len(s), np.nan)
        if f.any():
            v = s[f]
            z[f] = (v - v.min()) / (v.max() - v.min() + 1e-12)
        out[n] = z
    return out


def top_k_free(score, free, k):
    """Bool mask of the k highest-scoring free units (stable order for ties)."""
    score, free = np.asarray(score, float), np.asarray(free, bool)
    idx = np.flatnonzero(free)
    k = int(min(max(k, 0), len(idx)))
    keep = np.zeros(len(score), bool)
    if k:
        order = idx[np.argsort(-score[idx], kind="stable")]
        keep[order[:k]] = True
    return keep


def target_counts(sizes, rho, layers=None):
    return {n: int(round(rho * N)) for n, N in sizes.items() if layers is None or n in layers}


def by_counts(scores, free, counts):
    """counts: {layer: k}; layers without a count keep all their free units. Returns (keep, shortfall)."""
    keep, short = {}, {}
    for n, s in scores.items():
        f = np.asarray(free[n], bool)
        if n in counts:
            k = int(counts[n])
            keep[n] = top_k_free(s, f, k)
            if int(f.sum()) < k:
                short[n] = k - int(f.sum())
        else:
            keep[n] = f.copy()
    return keep, short


def budget(scores, free, sizes, rho, layers=None):
    return by_counts(scores, free, target_counts(sizes, rho, layers))


def _threshold_keep(norm, free, taus, layers):
    keep = {}
    for n, z in norm.items():
        f = np.asarray(free[n], bool)
        if n in taus:
            k = f & (np.nan_to_num(z, nan=-1.0) >= taus[n])
            if f.any() and not k.any():                 # Eq. 14 keeps at least the best unit
                k[np.nanargmax(np.where(f, z, np.nan))] = True
            keep[n] = k
        else:
            keep[n] = f.copy()
    return keep


def _tau_family(layers, grid):
    if len(layers) <= 2:
        for combo in itertools.product(grid, repeat=len(layers)):
            yield dict(zip(layers, combo))
        return
    seen = set()
    for i, _ in enumerate(grid):
        for layer in [None] + list(layers):
            for d in ([0] if layer is None else [-1, 1]):
                taus = {n: grid[i] for n in layers}
                if layer is not None:
                    j = i + d
                    if not 0 <= j < len(grid):
                        continue
                    taus[layer] = grid[j]
                key = tuple(taus[n] for n in layers)
                if key not in seen:
                    seen.add(key)
                    yield taus


def asfs_grid(scores, free, sizes, rho, evaluate, new_params, grid, tol=0.25, layers=None):
    """
    evaluate(keep) -> validation accuracy (same evaluator for every scorer); new_params(keep) -> parameters the
    candidate's new units would own. Returns (keep, chosen taus, table of candidates).
    """
    layers = [n for n in scores if (layers is None or n in layers) and np.asarray(free[n]).any()]
    norm = normalise_free(scores, free)
    budget_keep, _ = budget(scores, free, sizes, rho, layers)
    limit = (1 + tol) * new_params(budget_keep)
    table = []
    for taus in _tau_family(layers, list(grid)):
        keep = _threshold_keep(norm, free, taus, layers)
        p = new_params(keep)
        row = dict(taus=taus, kept={n: int(k.sum()) for n, k in keep.items()}, new_params=int(p),
                   feasible=bool(p <= limit))
        if row["feasible"]:
            row["val_acc"] = float(evaluate(keep))
        table.append((row, keep))
    feasible = [(r, k) for r, k in table if r["feasible"]]
    if not feasible:                                  # every candidate too large: take the smallest
        r, k = min(table, key=lambda rk: rk[0]["new_params"])
        r["val_acc"] = float(evaluate(k))
        feasible = [(r, k)]
    best_row, best_keep = max(feasible, key=lambda rk: (rk[0]["val_acc"], -rk[0]["new_params"]))
    return best_keep, best_row["taus"], [r for r, _ in table]
