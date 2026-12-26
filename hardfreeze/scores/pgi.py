"""
pgi.py – Principal Gradient Importance per unit [paper §4, Eq. 12–13], for one task's head.

The "aligned" reading of Eq. 12, which every scorer here except pgi_literal uses:

  s_jk  = ⟨ e_j , u_k ⊙ w̄^(f) ⟩          (Eq. 12)
  PGI_j = (1/K) Σ_k |s_jk|                (Eq. 13 before the min–max normaliser, which the harness applies
                                           over the free units of each layer)

u_k ∈ R^{C_t} are the principal components of the task's correct − incorrect PG1 contrast
(asfs.pipeline.output_contrast on ctx.pg), w̄^(f) ∈ R^{C_t} is the mean of head t's weight over its inputs (one
value per output unit), and e_j ∈ R^{C_t} is unit j's effective linear weight to every output unit.

Write d_j ∈ R^{C_t} for the effective weight from unit j's output *after* BatchNorm's normalisation and scale:

  last unit layer L:  d_j = mean over j's input positions of the head columns it feeds
  earlier layers:     D_ℓ = M_{ℓ+1}ᵀ (a_{ℓ+1} ⊙ D_{ℓ+1}),   a = γ / √(σ² + ε), or 1 without BatchNorm,
                      M[i, j] = Σ_kernel W_{ℓ+1}[i, j]       (conv after conv)
                              = mean_positions W_{ℓ+1}[i, j·hw + p]   (FC after conv: Conv6Net fc1)
                              = W_{ℓ+1}[i, j]               (FC after FC)

ReLU and pooling are ignored, so this is a linear surrogate of unit j's structural path to the output.

  e_j = γ_j · d_j     (bn="gamma", the default). BatchNorm hands the next layer a signal whose size is set by γ_j
                      alone, so this is the unit's effect on the outputs per unit of normalised signal.
  e_j = a_j · d_j     (bn="gamma_over_sigma", the W1 formula). Multiplying a filter's weights by c multiplies its
                      σ_j by c and leaves the network's function unchanged, but divides this e_j by c, so the
                      score depends on a filter scale that has no effect on the network. Kept as pgi_aligned_w1.

Inside the recursion a = γ/σ is right in both cases: there it multiplies W_{ℓ+1}, and the two scales cancel.
Units without BatchNorm (LeNet; Conv6Net fc1) have e_j = d_j in both. They have a rescaling of their own (incoming
weights × c, outgoing weights ÷ c) to which no score in this file is invariant.

Scorers:
  pgi_aligned     the PGI described above
  pgi_aligned_w1  the same with e_j = a_j · d_j: the formula of the W1 reproduction (ASF-S
                  studies/cifar10-repro/asfs/pgi.py). Use it only to compare with W1 numbers. Equal to pgi_aligned
                  on LeNet. For Conv6Net the last unit layer here is fc1 and w̄^(f) is the mean of the task head
                  (fc2) alone; the W1/W2 code used the composite fc2·fc1, which changes w̄ but not e_j.
  pgi_cos         magnitude-free diagnostic: mean_k |cos(e_j, u_k ⊙ w̄^(f))|. The MNIST sanity study found PGI ranks
                  close to weight magnitude (Spearman 0.85–0.93); pgi_cos asks what PG1 adds once the unit's size
                  is removed.
  pgi_randdir     control: pgi_aligned with u_1…u_K replaced by K random orthonormal directions (seeded, one draw
                  per task). Everything else is the same, including K and the cases where PGI is undefined, so the
                  difference from pgi_aligned is what PG1 contributes.
  pgi_literal     the authors' own procedure (reference/min_scripts in the ASF-S repository): PG1 from one image per
                  class and group (asfs/single_image.py), every vector in Eq. 12 cut to its first
                  n = min(len(w_j), D, C_t) entries, and |mean_k s_jk| instead of Eq. 13's mean_k |s_jk|. With 5
                  classes per task it reads only the first 5 incoming weights of each unit.
"""

import numpy as np
import torch.nn as nn

from . import register
from ..asfs.pipeline import output_activations, output_contrast
from ..asfs.single_image import single_image_components

BN_MODES = ("gamma", "gamma_over_sigma")


def _np(t):
    return t.detach().cpu().double().numpy()


def _bn_scale(view, spec, mode):
    """Per-unit BatchNorm factor: γ, or γ/√(σ² + ε). Ones for a unit layer without BatchNorm."""
    if spec.bn is None:
        return np.ones(view.widths[spec.name])
    bn = getattr(view, spec.bn)
    if mode == "gamma":
        return _np(bn.weight)
    if mode == "gamma_over_sigma":
        return _np(bn.weight) / np.sqrt(_np(bn.running_var) + bn.eps)
    raise ValueError(f"unknown bn mode {mode!r}; choose from {BN_MODES}")


def effective_output_vectors(view, task, bn="gamma"):
    """{layer: E (units, C_t)}: each unit's effective linear weight e_j to every output unit of head `task`."""
    H = _np(view.head(task).weight)                                  # (C, D)
    specs = view.UNIT_LAYERS
    last = specs[-1]
    n_last = view.widths[last.name]
    hw = H.shape[1] // n_last
    D = {last.name: H.reshape(H.shape[0], n_last, hw).mean(2).T}     # d_j: before the unit's own BatchNorm factor
    for i in range(len(specs) - 2, -1, -1):
        s, nxt = specs[i], specs[i + 1]
        mod = getattr(view, nxt.name)
        W = _np(mod.weight)
        if isinstance(mod, nn.Conv2d):
            M = W.sum((2, 3))                                        # (F_next, F)
        else:
            n = view.widths[s.name]
            M = W.reshape(W.shape[0], n, W.shape[1] // n).mean(2)    # (F_next, F); hw = 1 for FC after FC
        # always γ/σ here: it multiplies W_{ℓ+1}, whose scale it cancels
        D[s.name] = M.T @ (_bn_scale(view, nxt, "gamma_over_sigma")[:, None] * D[nxt.name])
    return {s.name: _bn_scale(view, s, bn)[:, None] * D[s.name] for s in specs}


def _contrast(view, ctx):
    out = output_contrast(view, ctx.pg, ctx.task, seed=ctx.seed, **ctx.pgi)
    ctx.info["pgi"] = out["diag"]
    return out["components"]


def scores_from_components(view, task, components, cosine=False, bn="gamma"):
    """Raw PGI (or its cosine variant) per unit from given PCA components (K, C_t) of head `task`."""
    w_bar = _np(view.head(task).weight).mean(1)                      # (C,)
    T = np.asarray(components, float) * w_bar[None, :]              # u_k ⊙ w̄^(f)
    if cosine:
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    out = {}
    for n, E in effective_output_vectors(view, task, bn).items():
        if cosine:
            E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        out[n] = np.abs(E @ T.T).mean(1)
    return out


def random_directions(k, n_units, seed):
    """k orthonormal rows in R^n_units, uniformly random. Its random stream is separate from the PG1 sample draw."""
    A = np.random.default_rng([seed, 1]).standard_normal((n_units, k))
    Q, R = np.linalg.qr(A)
    return (Q * np.sign(np.diag(R))).T


def literal_scores(view, task, components):
    """The authors' compute_importance (min_scripts/pg_pruning_conv2.py) before its min–max normalisation."""
    avg_fc = _np(view.head(task).weight).mean(0)                     # mean over output units: (D,)
    U = np.asarray(components, float)
    out = {}
    for s in view.UNIT_LAYERS:
        w = _np(getattr(view, s.name).weight)
        w = w.reshape(w.shape[0], -1)
        n = min(w.shape[1], len(avg_fc), U.shape[1])
        out[s.name] = np.abs((w[:, :n] @ (U[:, :n] * avg_fc[None, :n]).T).mean(1))
    return out


@register("pgi_aligned")
def pgi_aligned(view, ctx):
    return scores_from_components(view, ctx.task, _contrast(view, ctx))


@register("pgi_aligned_w1")
def pgi_aligned_w1(view, ctx):
    return scores_from_components(view, ctx.task, _contrast(view, ctx), bn="gamma_over_sigma")


@register("pgi_cos")
def pgi_cos(view, ctx):
    return scores_from_components(view, ctx.task, _contrast(view, ctx), cosine=True)


@register("pgi_randdir")
def pgi_randdir(view, ctx):
    U = _contrast(view, ctx)                                         # only its shape is used
    return scores_from_components(view, ctx.task, random_directions(*U.shape, seed=ctx.seed))


@register("pgi_literal")
def pgi_literal(view, ctx):
    acts, labels, correct = output_activations(view, ctx.pg, ctx.task)
    out = single_image_components(acts, labels, correct, k=ctx.pgi.get("k", 4), seed=ctx.seed)
    ctx.info["pgi"] = out["diag"]
    return literal_scores(view, ctx.task, out["components"])
