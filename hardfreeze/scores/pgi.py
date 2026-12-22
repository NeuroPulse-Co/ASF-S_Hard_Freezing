"""
pgi.py – Principal Gradient Importance per unit [paper §4, Eq. 12–13], for one task's head.

  s_jk  = ⟨ e_j , u_k ⊙ w̄^(f) ⟩          (Eq. 12, "aligned" reading)
  PGI_j = (1/K) Σ_k |s_jk|                (Eq. 13 before the min–max normaliser, which the harness applies
                                           over the free units of each layer)

u_k ∈ R^{C_t} are the principal components of the task's correct − incorrect PG1 contrast
(asfs.pipeline.output_contrast on ctx.pg), w̄^(f) ∈ R^{C_t} is the mean of head t's weight over its inputs (one
value per output unit), and e_j ∈ R^{C_t} is unit j's effective linear weight to every output unit:

  last unit layer L:  e_j = a_j · mean over j's input positions of the head columns it feeds
  earlier layers:     E_ℓ = a_ℓ ⊙ (M_{ℓ+1}ᵀ E_{ℓ+1}),
                      M[i, j] = Σ_kernel W_{ℓ+1}[i, j]       (conv after conv)
                              = mean_positions W_{ℓ+1}[i, j·hw + p]   (FC after conv: Conv6Net fc1)
                              = W_{ℓ+1}[i, j]               (FC after FC)
  a_j = γ_j / √(σ²_j + ε) for a unit with BatchNorm, 1 otherwise. ReLU and pooling are ignored, so e_j is a
  linear surrogate of unit j's structural path to the output.

This is the "aligned" PGI of the W1 reproduction (ASF-S studies/cifar10-repro/asfs/pgi.py), the only PGI variant
that beat random selection there; on dense Conv2Net with one head it gives the same numbers (tests/test_pgi.py).
For Conv6Net the last unit layer here is fc1 and w̄^(f) is the mean of the task head (fc2) alone; the W1/W2 code
used the composite fc2·fc1, which changes w̄ but not e_j.

pgi_cos is a magnitude-free diagnostic: mean_k |cos(e_j, u_k ⊙ w̄^(f))|. The MNIST sanity study found PGI ranks
close to weight magnitude (Spearman 0.85–0.93); pgi_cos asks what PG1 adds once the unit's size is removed.
"""

import numpy as np
import torch.nn as nn

from . import register
from ..asfs.pipeline import output_contrast


def _np(t):
    return t.detach().cpu().double().numpy()


def _bn_scale(view, spec):
    if spec.bn is None:
        return np.ones(view.widths[spec.name])
    bn = getattr(view, spec.bn)
    return _np(bn.weight) / np.sqrt(_np(bn.running_var) + bn.eps)


def effective_output_vectors(view, task):
    """{layer: E (units, C_t)}: each unit's effective linear weight to every output unit of head `task`."""
    H = _np(view.head(task).weight)                                  # (C, D)
    specs = view.UNIT_LAYERS
    last = specs[-1]
    n_last = view.widths[last.name]
    hw = H.shape[1] // n_last
    E = {last.name: _bn_scale(view, last)[:, None] * H.reshape(H.shape[0], n_last, hw).mean(2).T}
    for i in range(len(specs) - 2, -1, -1):
        s, nxt = specs[i], specs[i + 1]
        mod = getattr(view, nxt.name)
        W = _np(mod.weight)
        if isinstance(mod, nn.Conv2d):
            M = W.sum((2, 3))                                        # (F_next, F)
        else:
            n = view.widths[s.name]
            M = W.reshape(W.shape[0], n, W.shape[1] // n).mean(2)    # (F_next, F); hw = 1 for FC after FC
        E[s.name] = _bn_scale(view, s)[:, None] * (M.T @ E[nxt.name])
    return E


def _contrast(view, ctx):
    out = output_contrast(view, ctx.pg, ctx.task, seed=ctx.seed, **ctx.pgi)
    ctx.info["pgi"] = out["diag"]
    return out["components"]


def scores_from_components(view, task, components, cosine=False):
    """Raw PGI (or its cosine variant) per unit from given PCA components (K, C_t) of head `task`."""
    w_bar = _np(view.head(task).weight).mean(1)                      # (C,)
    T = np.asarray(components, float) * w_bar[None, :]              # u_k ⊙ w̄^(f)
    if cosine:
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    out = {}
    for n, E in effective_output_vectors(view, task).items():
        if cosine:
            E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        out[n] = np.abs(E @ T.T).mean(1)
    return out


@register("pgi_aligned")
def pgi_aligned(view, ctx):
    return scores_from_components(view, ctx.task, _contrast(view, ctx))


@register("pgi_cos")
def pgi_cos(view, ctx):
    return scores_from_components(view, ctx.task, _contrast(view, ctx), cosine=True)
