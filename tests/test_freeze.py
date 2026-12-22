"""Hard freezing: frozen units stay bit-identical, earlier tasks' outputs do not change, strict edges hold."""

import numpy as np
import torch
import torch.nn.functional as F

from conftest import random_input, small_net
from hardfreeze.ownership import Ownership, capacity, check_strict, reinit_free, unit_params, zero_back_edges
from hardfreeze.protect import HardFreeze, digest


def _consolidate_task1(net, seed=0):
    own = Ownership.from_net(net)
    rng = np.random.default_rng(seed)
    keep = {n: rng.random(k) < 0.5 for n, k in net.sizes().items()}
    for n in keep:
        keep[n][0] = True
    own.assign(1, keep)
    zero_back_edges(net, own)
    net.set_bn_frozen(own.consolidated())
    return own


def _train_task2(net, own, steps=25, restore=True, wd=5e-4):
    """restore=False: mask the gradients of every frozen entry but do not restore them after the step
    (what a naive implementation would do)."""
    net.set_gates(None)
    prot = HardFreeze(net, own.consolidated())
    params = [p for n, p in net.named_parameters() if not n.startswith("heads.")] + list(net.head(2).parameters())
    opt = torch.optim.Adam(params, lr=1e-2, weight_decay=wd)
    g = torch.Generator().manual_seed(1)
    net.train()
    for _ in range(steps):
        x = torch.randn((16,) + tuple(net.input_shape), generator=g)
        y = torch.randint(0, 5, (16,), generator=g)
        loss = F.cross_entropy(net(x, 2), y)
        opt.zero_grad()
        loss.backward()
        prot.before_step()
        opt.step()
        if restore:
            prot.after_step()
    return prot


def test_frozen_units_bit_identical_and_task1_outputs_unchanged(arch):
    net = small_net(arch)
    own = _consolidate_task1(net)
    x = random_input(arch)
    net.eval(); net.set_gates(own.mask(1))
    ref = net(x, 1).detach().clone()
    d = digest(net, own.consolidated())

    reinit_free(net, own, torch.Generator().manual_seed(3))
    prot = _train_task2(net, own)
    assert prot.max_drift() == 0.0
    assert digest(net, own.consolidated()) == d
    net.eval(); net.set_gates(own.mask(1))
    assert torch.equal(net(x, 1), ref)                       # backward transfer exactly 0
    assert check_strict(net, own) == 0.0


def test_gradient_masking_alone_leaks_under_adam_weight_decay():
    """Why HardFreeze restores frozen entries: Adam adds λ·w inside step(), so masked gradients still move them.
    Without weight decay, masking alone is enough, which isolates weight decay as the cause."""
    for wd, leaks in ((5e-4, True), (0.0, False)):
        net = small_net("lenet")
        own = _consolidate_task1(net)
        d = digest(net, own.consolidated())
        _train_task2(net, own, steps=5, restore=False, wd=wd)
        assert (digest(net, own.consolidated()) != d) == leaks


def test_new_units_never_read_later_units(arch):
    net = small_net(arch)
    own = _consolidate_task1(net)
    reinit_free(net, own, torch.Generator().manual_seed(3))
    _train_task2(net, own, steps=5)
    rng = np.random.default_rng(5)
    keep2 = {n: (o == 0) & (rng.random(len(o)) < 0.5) for n, o in own.owner.items()}
    own.assign(2, keep2)
    zero_back_edges(net, own)
    assert check_strict(net, own) == 0.0
    # task-1 units with every task-2 unit perturbed: task-1 output unchanged
    x = random_input(arch)
    net.eval(); net.set_gates(own.mask(1))
    ref = net(x, 1).detach().clone()
    with torch.no_grad():
        for s in net.UNIT_LAYERS:
            rows = torch.as_tensor(own.owned_by(2)[s.name])
            getattr(net, s.name).weight[rows] += 1.0
    assert torch.equal(net(x, 1), ref)


def test_ownership_and_capacity_accounting():
    net = small_net("conv2net")
    own = _consolidate_task1(net)
    with np.testing.assert_raises(ValueError):
        own.assign(2, own.consolidated())                    # cannot take consolidated units
    cap = {r["layer"]: r for r in capacity(net, own)}
    for n, o in own.owner.items():
        assert cap[n]["used_units"] == int((o > 0).sum())
    up = unit_params(net, own.owner)
    # conv1 reads the image: 3·3·3 weights + bias + 2 BN
    assert set(up["conv1"].tolist()) == {3 * 9 + 1 + 2}
    # a task-1 conv2 unit reads only task-1 conv1 units
    j = int(np.flatnonzero(own.owner["conv2"] == 1)[0])
    assert up["conv2"][j] == int((own.owner["conv1"] == 1).sum()) * 9 + 3
    restored = Ownership.from_state_dict(own.state_dict())
    assert all(np.array_equal(restored.owner[n], o) for n, o in own.owner.items())
