"""
Reference implementation for the golden test: the aligned PGI of the W1 reproduction, copied verbatim from
ASF-S@3f08f77:studies/cifar10-repro/asfs/pgi.py (functions minmax, scores, output_weight, bn_scale,
effective_output_vectors, pgi_aligned). Do not edit: the pgi_aligned_w1 scorer must agree with it on dense
Conv2Net with a single head.
"""

import numpy as np
import torch


def minmax(x):
    x = np.asarray(x, float)
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def scores(Wvec, targets, abs_of_mean=False):
    """Wvec (F, D) unit vectors, targets (K, D) → PGI (F,) per Eq. 12–13."""
    s = Wvec @ targets.T                                          # (F, K): s_ik
    imp = np.abs(s.mean(1)) if abs_of_mean else np.abs(s).mean(1)
    return minmax(imp)


def output_weight(model):
    """Linear map from the last conv's flattened output to the output units (C, D_in).
    Conv2Net: fc. Conv6Net: fc2 @ fc1 (ReLU and dropout ignored)."""
    Ws = [getattr(model, n).weight.detach().cpu().double().numpy() for n in model.FC_LAYERS]
    out = Ws[-1]
    for W in reversed(Ws[:-1]):
        out = out @ W
    return out


def bn_scale(bn):
    return (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().cpu().double().numpy()


def effective_output_vectors(model):
    """{conv name: E (F, C)}: each filter's effective linear weight to every output unit."""
    Wout = output_weight(model)                                   # (C, F_last * hw)
    seq = model.CONV_SEQ
    last_conv, last_bn, _ = seq[-1]
    F_last = getattr(model, last_conv).out_channels
    hw = Wout.shape[1] // F_last
    E = {}
    e = Wout.reshape(Wout.shape[0], F_last, hw).mean(2).T         # (F_last, C): channel-major flatten
    E[last_conv] = bn_scale(getattr(model, last_bn))[:, None] * e
    for (conv, bn, nxt) in reversed(seq[:-1]):
        Wn = getattr(model, nxt).weight.detach().cpu().double().numpy()   # (F_next, F, kh, kw)
        M = Wn.sum((2, 3))                                                # (F_next, F)
        E[conv] = bn_scale(getattr(model, bn))[:, None] * (M.T @ E[nxt])
    return E


def pgi_aligned(model, components, abs_of_mean=False):
    """{conv name: PGI (F,)} in aligned mode. components: (K, C)."""
    w_bar = output_weight(model).mean(1)                          # (C,)
    targets = components * w_bar[None, :]                         # u_k ⊙ w̄^(f)
    return {name: scores(E, targets, abs_of_mean) for name, E in effective_output_vectors(model).items()}
