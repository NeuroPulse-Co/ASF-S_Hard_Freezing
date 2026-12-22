"""PGI: agreement with the W1 implementation, and the cases where it is undefined."""

import numpy as np
import pytest
import torch

import reference_w1_pgi as W1
from conftest import small_net
from hardfreeze.asfs.pipeline import PGIUndefined, contrast_from_acts
from hardfreeze.models import Conv2Net
from hardfreeze.scores.pgi import effective_output_vectors, scores_from_components


class _W1Shim:
    """Exposes our Conv2Net (head 1) under the attribute names the W1 code expects."""
    CONV_SEQ = [("conv1", "bn1", "conv2"), ("conv2", "bn2", None)]
    FC_LAYERS = ["fc"]

    def __init__(self, net):
        self.conv1, self.bn1, self.conv2, self.bn2 = net.conv1, net.bn1, net.conv2, net.bn2
        self.fc = net.head(1)


def test_pgi_aligned_matches_w1_on_dense_conv2net():
    torch.manual_seed(0)
    net = Conv2Net()                                      # full size, 32×32 input, one 10-class head
    net.add_head(1, 10)
    with torch.no_grad():
        for bn in (net.bn1, net.bn2):
            bn.weight.uniform_(0.5, 1.5); bn.running_var.uniform_(0.5, 2.0)
    comps = np.linalg.qr(np.random.default_rng(0).standard_normal((10, 4)))[0].T     # (4, 10)
    ref = W1.pgi_aligned(_W1Shim(net), comps)
    ours = scores_from_components(net, 1, comps)
    # W1 computes the BatchNorm scale γ/√(σ²+ε) in float32 before converting to float64; we compute it in
    # float64. The formula is the same, so agreement is to float32 precision.
    for layer in ("conv1", "conv2"):
        np.testing.assert_allclose(W1.minmax(ours[layer]), ref[layer], rtol=1e-5, atol=1e-6)
        assert (np.argsort(W1.minmax(ours[layer])) == np.argsort(ref[layer])).mean() > 0.95   # same ranking


def test_effective_vectors_shapes(arch):
    net = small_net(arch, n_heads=1, classes=5).eval()
    E = effective_output_vectors(net, 1)
    for n, k in net.sizes().items():
        assert E[n].shape == (k, 5)


def _acts(C, n=400, seed=0, flip=0.3):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, C, n)
    acts = rng.standard_normal((n, C)) + 2.0 * np.eye(C)[labels]
    preds = np.where(rng.random(n) < flip, rng.integers(0, C, n), labels)
    acts[np.arange(n), preds] += 3.0
    return acts, labels, acts.argmax(1) == labels


def test_pgi_undefined_for_two_class_heads():
    acts, labels, correct = _acts(2)
    with pytest.raises(PGIUndefined, match="fewer than 3"):
        contrast_from_acts(acts, labels, correct, S_min=3)


def test_pgi_undefined_without_enough_misclassified_samples():
    acts, labels, correct = _acts(5, flip=0.0)
    with pytest.raises(PGIUndefined, match="classes have"):
        contrast_from_acts(acts, labels, correct, S_min=10)


def test_pgi_defined_for_five_classes():
    acts, labels, correct = _acts(5, n=1000)
    out = contrast_from_acts(acts, labels, correct, S_min=5)
    assert out["components"].shape == (4, 5)          # K = min(4, n_valid − 1)
    assert out["diag"]["n_valid"] == 5
    assert out["diag"]["topK_explained"] == pytest.approx(1.0)   # rank ≤ 4: PCA keeps everything at C = 5
