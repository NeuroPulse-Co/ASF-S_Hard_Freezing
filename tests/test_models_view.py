"""Gating, OwnedBatchNorm2d and compact views."""

import numpy as np
import torch

from conftest import random_input, random_masks, small_net
from hardfreeze.models import OwnedBatchNorm2d
from hardfreeze.view import check_equivalence, extract


def test_extract_equals_gated_forward(arch):
    net = small_net(arch).eval()
    x = random_input(arch)
    for seed in range(3):
        keep = random_masks(net, 0.6, seed)
        view = extract(net, keep)
        for t in (1, 2):
            assert check_equivalence(net, view, keep, t, x) < 1e-5
        assert sum(p.numel() for p in view.parameters()) < sum(p.numel() for p in net.parameters())


def test_gate_silences_a_unit_but_zero_weights_do_not():
    """With BatchNorm + ReLU, a filter with zero weights still outputs ReLU(β − γμ/σ); only the gate silences it."""
    net = small_net("conv2net").eval()
    x = random_input("conv2net")
    keep = {n: np.ones(k, bool) for n, k in net.sizes().items()}
    keep["conv1"][0] = False
    net.set_gates(keep)
    ref = net(x, 1).detach().clone()
    with torch.no_grad():
        net.conv1.weight[0].normal_(); net.conv1.bias[0] = 3.0
    assert torch.allclose(net(x, 1), ref)           # gated: changing the unit changes nothing

    net.set_gates(None)
    with torch.no_grad():
        net.conv1.weight[0].zero_(); net.conv1.bias[0] = 0.0
        net.bn1.bias[0] = 1.0
    out_zero = net(x, 1)
    net.set_gates(keep)
    assert not torch.allclose(out_zero, net(x, 1))  # zeroed weights alone are not silent


def test_owned_bn_frozen_channels():
    torch.manual_seed(0)
    bn = OwnedBatchNorm2d(4)
    with torch.no_grad():
        bn.running_mean.copy_(torch.tensor([0.5, -0.2, 0.1, 0.0]))
        bn.running_var.copy_(torch.tensor([2.0, 0.5, 1.5, 1.0]))
    bn.frozen.copy_(torch.tensor([True, False, True, False]))
    rm, rv = bn.running_mean.clone(), bn.running_var.clone()
    x = torch.randn(8, 4, 5, 5) * 3 + 1
    bn.train()
    y = bn(x)
    assert torch.equal(bn.running_mean[[0, 2]], rm[[0, 2]]) and torch.equal(bn.running_var[[0, 2]], rv[[0, 2]])
    assert not torch.equal(bn.running_mean[[1, 3]], rm[[1, 3]])
    # frozen channels are normalised with running statistics, free ones with batch statistics
    exp0 = (x[:, 0] - rm[0]) / torch.sqrt(rv[0] + bn.eps)
    assert torch.allclose(y[:, 0], exp0, atol=1e-5)
    xb = x[:, 1]
    exp1 = (xb - xb.mean()) / torch.sqrt(xb.var(unbiased=False) + bn.eps)
    assert torch.allclose(y[:, 1], exp1, atol=1e-5)
