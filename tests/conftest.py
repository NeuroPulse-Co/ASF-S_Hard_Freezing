import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from hardfreeze.models import build  # noqa: E402

SMALL_INPUT = {"lenet": (1, 8, 8), "conv2net": (3, 8, 8), "conv6net": (3, 16, 16)}
SMALL_WIDTHS = {"lenet": {"fc1": 12, "fc2": 8},
                "conv2net": {"conv1": 6, "conv2": 8},
                "conv6net": {"conv1": 4, "conv2": 4, "conv3": 6, "conv4": 6, "conv5": 8, "conv6": 8, "fc1": 10}}


def small_net(arch, n_heads=2, classes=5, seed=0, bn_stats=True):
    torch.manual_seed(seed)
    net = build(arch, widths=SMALL_WIDTHS[arch], input_shape=SMALL_INPUT[arch])
    for t in range(1, n_heads + 1):
        net.add_head(t, classes)
    if bn_stats:  # non-trivial BatchNorm state, so BN bugs are visible
        g = torch.Generator().manual_seed(seed + 1)
        for s in net.UNIT_LAYERS:
            if s.bn is not None:
                bn = getattr(net, s.bn)
                n = bn.num_features
                with torch.no_grad():
                    bn.weight.copy_(torch.rand(n, generator=g) + 0.5)
                    bn.bias.copy_(torch.randn(n, generator=g) * 0.3)
                    bn.running_mean.copy_(torch.randn(n, generator=g) * 0.2)
                    bn.running_var.copy_(torch.rand(n, generator=g) + 0.5)
    return net


def random_input(arch, n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n,) + SMALL_INPUT[arch], generator=g)


def random_masks(net, p=0.5, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for n, k in net.sizes().items():
        m = rng.random(k) < p
        m[rng.integers(k)] = True        # never empty
        out[n] = m
    return out


@pytest.fixture(params=["lenet", "conv2net", "conv6net"])
def arch(request):
    return request.param
