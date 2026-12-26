"""
single_image.py – PG1 as the ASF-S authors' scripts compute it, for the pgi_literal scorer.

Follows reference/min_scripts/pg_ext_2.py (ASF-S repository), which departs from the paper's Eq. 1–9:
  * S = 1: one randomly chosen image per (class, correct | incorrect) group. The cosine of two scalars is ±1, so
    PG1 depends only on the signs of that image's outputs.
  * σ = 0.1, α = 0.5.
  * K is row-normalised to a Markov matrix M, and a symmetric eigensolver is applied to M, which is not symmetric
    (it reads the lower triangle only). v₂ is scaled by λ₂^t, t = 0.5.
  * no sign alignment before the correct − incorrect difference.

Two changes were needed to run it on every task of a sequence:
  * the image choice is seeded (the original is not);
  * when all outputs of an image share a sign, λ₂ is zero up to rounding and λ₂^0.5 can be NaN; λ₂ is clipped at 0.
"""

import numpy as np

from .contrast import pca
from .pipeline import SPLITS, PGIUndefined, draw

SIGMA, ALPHA, T = 0.1, 0.5, 0.5


def pg1_single_image(x):
    """x: (N,) output activations of one image → PG1 (N,), scaled by λ₂^0.5."""
    s = np.sign(np.asarray(x, float))                 # sklearn's cosine_similarity of 1-dimensional rows
    W = np.exp(-(1.0 - np.outer(s, s)) ** 2 / (2.0 * SIGMA ** 2)) + 1e-6
    W[np.diag_indices_from(W)] += 1e-10
    d = W.sum(1) ** -ALPHA
    K = d[:, None] * W * d[None, :]
    M = K / (K.sum(1, keepdims=True) + 1e-10)
    lam, V = np.linalg.eigh(M)                        # ascending
    return max(lam[-2], 0.0) ** T * V[:, -2]


def single_image_components(acts, labels, correct, k=4, seed=42):
    """
    acts (n, C), labels (n,), correct (n,) → dict(components (K, C), diag). A class is used if it has at least one
    correct and one incorrect image. K = min(k, n_valid − 1), as in pipeline.contrast_from_acts.
    """
    n_units = acts.shape[1]
    if n_units < 3:
        raise PGIUndefined(f"the task head has {n_units} output units; PGI needs at least 3")
    rng = np.random.default_rng(seed)
    dG, valid = [], []
    for c in range(n_units):
        i = {s: draw(labels, correct, c, s, 1, rng) for s in SPLITS}
        valid.append(all(len(v) for v in i.values()))
        if valid[-1]:
            dG.append(pg1_single_image(acts[i["correct"][0]]) - pg1_single_image(acts[i["incorrect"][0]]))
    n_valid = len(dG)
    if n_valid < 2:
        raise PGIUndefined(f"only {n_valid} classes have a correct and an incorrect image (need 2)")
    dG = np.array(dG)
    if float(np.abs(dG - dG.mean(0)).max()) < 1e-12:
        raise PGIUndefined("the centred single-image contrast matrix is zero")
    k_eff = min(k, n_valid - 1)
    comps, ratio, _ = pca(dG, k_eff)
    diag = dict(n_units=int(n_units), S=1, sigma=SIGMA, valid=valid, n_valid=n_valid, K=k_eff,
                explained=[round(float(r), 4) for r in ratio])
    return dict(components=comps, dG=dG, diag=diag)
