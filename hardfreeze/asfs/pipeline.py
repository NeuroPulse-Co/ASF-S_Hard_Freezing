"""
pipeline.py – the output-layer contrast of one task (paper Eq. 1–11) with an explicit sample policy.

output_contrast(model, loader, task) runs the model's head `task` over the PG image set (the task's validation
split, no augmentation), draws up to S_max samples per (class, correct | incorrect) group, builds the AFC map W
of the C_t output units for every group (σ by the median rule over the task's groups), the first principal
gradient PG1 per group, the sign-aligned contrast ΔG and its principal components.

Differences from the single-task paper setting, all logged in the returned diagnostics:
  * A class enters ΔG only if both of its groups have at least S_min samples ("valid" classes; the rule of
    ASF-S studies/mnist-lenet-sanity/pg.py). Well-trained models leave few misclassified samples.
  * K = min(k, n_valid − 1): ΔG has n_valid rows, so after centring it has at most n_valid − 1 directions.
  * PGIUndefined is raised when the contrast carries no information:
      - C_t < 3: for a 2-unit head the diffusion operator is [[a, b], [b, a]] up to scaling, so v₂ is always
        [1, −1]/√2. Every PG1 is identical and ΔG = 0 (checked numerically on the W1 code).
      - fewer than min_classes valid classes;
      - ΔG is numerically zero.
"""

import numpy as np
import torch

from . import afc, contrast, pg

SPLITS = ("correct", "incorrect")


class PGIUndefined(RuntimeError):
    pass


@torch.no_grad()
def output_activations(model, loader, task):
    """(acts (N, C_t) float64, labels (N,), correct (N,)) of head `task`, eval mode, no augmentation."""
    was = model.training
    model.eval()
    acts, labels = [], []
    for x, y in loader:
        acts.append(model(x, task).double().cpu()); labels.append(y.cpu())
    model.train(was)
    acts, labels = torch.cat(acts).numpy(), torch.cat(labels).numpy()
    return acts, labels, acts.argmax(1) == labels


def draw(labels, correct, c, split, S, rng):
    """Up to S seeded sample indices of class c in the correct / incorrect group (as cifar10-repro step 3)."""
    pool = np.flatnonzero((labels == c) & (correct if split == "correct" else ~correct))
    return np.sort(rng.permutation(pool)[:S])


def contrast_from_acts(acts, labels, correct, S_max=50, S_min=10, sigma="median", eps=1e-6, alpha=0.5, k=4,
                       min_classes=3, seed=42):
    n_units = acts.shape[1]
    if n_units < 3:
        raise PGIUndefined(f"the task head has {n_units} output units; PG1 of a graph with fewer than 3 nodes "
                           f"is the same for every group, so the correct − incorrect contrast is zero")
    rng = np.random.default_rng(seed)
    classes = np.arange(n_units)
    idx = {(c, s): draw(labels, correct, c, s, S_max, rng) for c in classes for s in SPLITS}
    counts = np.array([[len(idx[(c, s)]) for s in SPLITS] for c in classes])
    valid = (counts >= S_min).all(1)
    n_valid = int(valid.sum())
    diag = dict(n_units=int(n_units), counts=counts.tolist(), valid=valid.tolist(), n_valid=n_valid,
                S_max=S_max, S_min=S_min, pg_accuracy=round(100 * float(correct.mean()), 3))
    if n_valid < min_classes:
        raise PGIUndefined(f"only {n_valid} classes have ≥ {S_min} correct and ≥ {S_min} incorrect samples "
                           f"(need {min_classes}); counts per class [correct, incorrect]: {counts.tolist()}")

    vc = classes[valid]
    A = {(c, s): afc.cosine_similarity(afc.activation_matrix(acts[idx[(c, s)]])) for c in vc for s in SPLITS}
    sig = afc.resolve_sigma(sigma, list(A.values()))
    g, lam = {}, {}
    for key, a in A.items():
        g[key], lam[key] = pg.pg1(afc.gaussian_affinity(a, sig, eps), alpha)
    dG, flip = contrast.contrast_matrix(np.array([g[(c, "correct")] for c in vc]),
                                        np.array([g[(c, "incorrect")] for c in vc]))
    if float(np.abs(dG - dG.mean(0)).max()) < 1e-12:
        raise PGIUndefined("the centred contrast matrix ΔG is zero: PG1 does not differ between correct and "
                           "incorrect samples in any direction")
    k_eff = max(1, min(k, n_valid - 1))
    comps, ratio, _ = contrast.pca(dG, k_eff)
    lam_arr = np.array(list(lam.values()))
    diag.update(sigma=round(sig, 5), K=k_eff, explained=[round(float(r), 4) for r in ratio],
                topK_explained=round(float(ratio[:k_eff].sum()), 4),
                gap12_min=round(float((lam_arr[:, 0] - lam_arr[:, 1]).min()), 6),
                gap23_min=round(float((lam_arr[:, 1] - lam_arr[:, 2]).min()), 6) if n_units > 2 else None,
                connectivity_min=round(min(afc.connectivity(afc.gaussian_affinity(a, sig, eps))
                                           for a in A.values()), 3),
                flipped=[int(c) for c in vc[flip]])
    return dict(components=comps, dG=dG, g=g, diag=diag)


def output_contrast(model, loader, task, **kw):
    acts, labels, correct = output_activations(model, loader, task)
    return contrast_from_acts(acts, labels, correct, **kw)
