"""
pg.py – first principal gradient PG1 by diffusion-map embedding [paper §4, Eq. 5–8].

Vendored from ASF-S@3f08f77:studies/cifar10-repro/asfs/pg.py ("paper" mode only; the "legacy" mode that
reproduced the authors' non-symmetric eigh is not needed here).

  D = diag(W 1)                    (Eq. 5)
  K = D^-α W D^-α,  α ∈ [0, 1]     (Eq. 6)  – symmetric, because W is
  K v_k = λ_k v_k,  λ_1 ≥ λ_2 ≥ …  (Eq. 7)
  g = v_2, unit length             (Eq. 8)

The sign of an eigenvector is arbitrary; it is fixed so that the largest-|·| entry is positive.
"""

import numpy as np


def diffusion_operator(W, alpha):
    """Eq. 5–6. Returns the symmetric K."""
    d = W.sum(1)
    d_a = d ** -alpha
    return d_a[:, None] * W * d_a[None, :]


def canonical_sign(v):
    """Flip v so its largest-magnitude entry is positive (eigenvector signs are arbitrary)."""
    return v if v[np.argmax(np.abs(v))] >= 0 else -v


def pg1(W, alpha):
    """Eq. 5–8. Returns (g, eigenvalues in descending order)."""
    K = diffusion_operator(W, alpha)
    lam, V = np.linalg.eigh(K)                    # ascending
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    g = V[:, 1] / np.linalg.norm(V[:, 1])
    return canonical_sign(g), lam
