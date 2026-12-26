"""PGI: agreement with W1, invariance to filter rescaling, the control and literal scorers, and undefined cases."""

import numpy as np
import pytest
import torch

import reference_w1_pgi as W1
from conftest import random_input, small_net
from hardfreeze import scores
from hardfreeze.asfs.pipeline import PGIUndefined, contrast_from_acts
from hardfreeze.asfs.single_image import pg1_single_image, single_image_components
from hardfreeze.models import Conv2Net
from hardfreeze.scores.pgi import (effective_output_vectors, literal_scores, random_directions,
                                   scores_from_components)


class _W1Shim:
    """Exposes our Conv2Net (head 1) under the attribute names the W1 code expects."""
    CONV_SEQ = [("conv1", "bn1", "conv2"), ("conv2", "bn2", None)]
    FC_LAYERS = ["fc"]

    def __init__(self, net):
        self.conv1, self.bn1, self.conv2, self.bn2 = net.conv1, net.bn1, net.conv2, net.bn2
        self.fc = net.head(1)


def test_pgi_aligned_w1_matches_w1_on_dense_conv2net():
    torch.manual_seed(0)
    net = Conv2Net()                                      # full size, 32×32 input, one 10-class head
    net.add_head(1, 10)
    with torch.no_grad():
        for bn in (net.bn1, net.bn2):
            bn.weight.uniform_(0.5, 1.5); bn.running_var.uniform_(0.5, 2.0)
    comps = np.linalg.qr(np.random.default_rng(0).standard_normal((10, 4)))[0].T     # (4, 10)
    ref = W1.pgi_aligned(_W1Shim(net), comps)
    ours = scores_from_components(net, 1, comps, bn="gamma_over_sigma")       # the pgi_aligned_w1 scorer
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


# ── invariance to filter rescaling ─────────────────────────────

def _comps(C=5, k=3, seed=0):
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((C, k)))[0].T


def _rescale_filters(net, seed=0):
    """Multiply each BatchNorm'd filter by its own c and adjust its BatchNorm statistics: the function is unchanged."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for s in net.UNIT_LAYERS:
            if s.bn is None:
                continue
            layer, bn = getattr(net, s.name), getattr(net, s.bn)
            c = 0.25 + 3.75 * torch.rand(bn.num_features, generator=g, dtype=torch.double)
            layer.weight *= c.view(-1, 1, 1, 1)
            if layer.bias is not None:
                layer.bias *= c
            bn.running_mean *= c
            bn.running_var.copy_((bn.running_var + bn.eps) * c ** 2 - bn.eps)
    return net


@pytest.mark.parametrize("name", ["conv2net", "conv6net"])
def test_pgi_aligned_ignores_a_filter_rescaling_that_keeps_the_function(name):
    net, big = (small_net(name, n_heads=1).double().eval() for _ in range(2))
    _rescale_filters(big)
    x = random_input(name).double()
    assert float((net(x, 1) - big(x, 1)).detach().abs().max()) < 1e-9                      # same network function
    a, b = scores_from_components(net, 1, _comps()), scores_from_components(big, 1, _comps())
    for n in a:
        np.testing.assert_allclose(a[n], b[n], rtol=1e-8)
    # the W1 formula is not invariant: this is the flaw the "gamma" mode fixes
    a, b = (scores_from_components(m, 1, _comps(), bn="gamma_over_sigma") for m in (net, big))
    assert all(np.abs(a[s.name] / b[s.name] - 1).max() > 0.1 for s in net.UNIT_LAYERS if s.bn is not None)


def test_pgi_aligned_equals_w1_formula_without_batchnorm():
    net = small_net("lenet", n_heads=1).eval()
    a, b = scores_from_components(net, 1, _comps()), scores_from_components(net, 1, _comps(), bn="gamma_over_sigma")
    assert all(np.array_equal(a[n], b[n]) for n in a)                 # LeNet results from before the fix stay valid


# ── pgi_randdir ────────────────────────────────────────────────

def test_random_directions_are_orthonormal_and_seeded():
    U = random_directions(4, 5, seed=1)
    np.testing.assert_allclose(U @ U.T, np.eye(4), atol=1e-12)
    assert np.array_equal(U, random_directions(4, 5, seed=1))
    assert not np.allclose(U, random_directions(4, 5, seed=2))


def _ctx(net, C=5, n=600, seed=7):
    """A PG set on which the network is often right and often wrong: labels are its predictions, 40% reshuffled."""
    x = random_input("lenet", n)
    with torch.no_grad():
        y = net(x, 1).argmax(1)
    g = torch.Generator().manual_seed(0)
    y = torch.where(torch.rand(n, generator=g) < 0.4, torch.randint(0, C, (n,), generator=g), y)
    return scores.ScoreContext(task=1, pg=[(x, y)], seed=seed, pgi=dict(S_min=3))


def test_pgi_randdir_differs_from_pgi_aligned_only_in_the_directions():
    net = small_net("lenet", n_heads=1).eval()
    a, r = _ctx(net), _ctx(net)
    real, rand = scores.get("pgi_aligned")(net, a), scores.get("pgi_randdir")(net, r)
    assert a.info == r.info                                            # same contrast, same K, same validity rules
    U = random_directions(a.info["pgi"]["K"], 5, seed=7)
    want = scores_from_components(net, 1, U)
    assert all(np.array_equal(rand[n], want[n]) and not np.allclose(rand[n], real[n]) for n in real)


# ── pgi_literal ────────────────────────────────────────────────

def test_single_image_pg1_is_the_sign_pattern():
    x = np.array([0.3, -2.0, 5.0, -0.1, 0.7])
    g = pg1_single_image(x)
    assert len(np.unique(g.round(6))) == 2
    assert len(set(np.sign(g[x > 0]))) == 1 and np.sign(g[0]) == -np.sign(g[1])
    np.testing.assert_allclose(np.abs(g), np.abs(pg1_single_image(np.sign(x) * [9, 1, 2, 8, 3])))
    assert np.isfinite(pg1_single_image(np.abs(x))).all()              # all outputs share a sign


def test_literal_scores_read_only_the_first_c_weights(arch):
    net = small_net(arch, n_heads=1).eval()
    U = _comps()
    a = literal_scores(net, 1, U)
    first = net.unit_names()[0]
    w = getattr(net, first).weight.detach().double().numpy().reshape(net.sizes()[first], -1)
    v = net.head(1).weight.detach().double().numpy().mean(0)
    np.testing.assert_allclose(a[first], [abs(np.mean([sum(w[i, d] * u[d] * v[d] for d in range(5)) for u in U]))
                                          for i in range(len(w))])
    with torch.no_grad():
        for n in net.unit_names():
            getattr(net, n).weight.flatten(1)[:, 5:] += 1.0            # weights beyond the first C = 5 entries
    b = literal_scores(net, 1, U)
    assert all(np.array_equal(a[n], b[n]) for n in a)


def test_pgi_literal_scorer_is_seeded_and_uses_one_image():
    net = small_net("lenet", n_heads=1).eval()
    with pytest.raises(PGIUndefined, match="contrast matrix is zero"):
        scores.get("pgi_literal")(net, _ctx(net))                      # untrained: every image has the same output signs
    with torch.no_grad():
        for m in (net.fc1, net.fc2, net.head(1)):
            m.bias.zero_()                                             # output signs now depend on the image
    c1, c2 = _ctx(net), _ctx(net)
    a, b = scores.get("pgi_literal")(net, c1), scores.get("pgi_literal")(net, c2)
    assert c1.info["pgi"]["S"] == 1 and all(np.array_equal(a[n], b[n]) for n in a)


def test_pgi_literal_undefined_cases():
    with pytest.raises(PGIUndefined, match="at least 3"):
        single_image_components(*_acts(2))
    with pytest.raises(PGIUndefined, match="need 2"):
        single_image_components(*_acts(5, flip=0.0))
