"""
models.py – maskable backbones for task-incremental hard freezing.

Every backbone is the paper's architecture with three additions:

  1. UNIT_LAYERS: the prunable / ownable layers in forward order, as UnitSpec(name, kind, bn, next).
     A *unit* is one conv filter or one hidden FC neuron. `next` is the following unit layer, or "head".
  2. A gate per unit layer (buffer `gate_<name>`, one value per unit). The gate multiplies the unit's output
     *after* BatchNorm and ReLU. Zeroing a filter's weights would not silence it, because BN and ReLU turn a
     zero map into the constant ReLU(β − γμ/σ) (see ASF-S studies/cifar10-repro/asfs/prune.py); gating the
     activation does.
  3. One head per task (`heads`, a ModuleDict keyed by str(task)). forward(x, task) uses head `task`.

BatchNorm layers are OwnedBatchNorm2d: channels marked `frozen` use their running statistics even in train
mode and never update them, so a consolidated unit computes the same function while later tasks train.

Architectures (paper Table 4 for the dense sizes):
  LeNet300_100   fc1(300) → fc2(100) → head                      (MNIST; no BatchNorm)
  Conv2Net       conv1(32)+bn → conv2(64)+bn → pool → head        (head reads 64·16·16 = 16384 features)
  Conv6Net       conv1..conv6 (32,32,64,64,128,128)+bn, pool every 2 → fc1(256) → dropout → head
                 fc1 is a shared, prunable unit layer here; the paper's output layer fc2 is the per-task head.

Widths can be overridden (`widths={...}`), which is how view.extract() builds compact per-task models.
"""

import math
from typing import NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnitSpec(NamedTuple):
    name: str               # attribute name of the nn.Conv2d / nn.Linear
    kind: str               # "conv" | "linear"
    bn: Optional[str]       # attribute name of its OwnedBatchNorm2d, or None
    next: str               # next unit layer name, or "head"


class OwnedBatchNorm2d(nn.BatchNorm2d):
    """
    BatchNorm2d with per-channel freezing. In train mode, channels with frozen[c] = True are normalised with
    their running statistics (not the batch statistics) and their running statistics are not updated;
    the other channels behave exactly like nn.BatchNorm2d. In eval mode it is a plain BatchNorm2d.
    The affine parameters of frozen channels are protected separately (protect.HardFreeze).
    """

    def __init__(self, num_features, **kw):
        super().__init__(num_features, **kw)
        self.register_buffer("frozen", torch.zeros(num_features, dtype=torch.bool))

    def forward(self, x):
        if not self.training or not bool(self.frozen.any()):
            return super().forward(x)
        self.num_batches_tracked.add_(1)
        factor = 1.0 / float(self.num_batches_tracked) if self.momentum is None else self.momentum
        dims = (0, 2, 3)
        mean_b = x.mean(dims)
        var_b = x.var(dims, unbiased=False)
        n = x.numel() // x.size(1)
        with torch.no_grad():
            free = ~self.frozen
            new_m = (1 - factor) * self.running_mean + factor * mean_b.detach()
            new_v = (1 - factor) * self.running_var + factor * var_b.detach() * n / max(n - 1, 1)
            self.running_mean.copy_(torch.where(free, new_m, self.running_mean))
            self.running_var.copy_(torch.where(free, new_v, self.running_var))
        mean = torch.where(self.frozen, self.running_mean, mean_b)
        var = torch.where(self.frozen, self.running_var, var_b)
        shape = (1, -1, 1, 1)
        y = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        if self.affine:
            y = y * self.weight.view(shape) + self.bias.view(shape)
        return y


class MaskableNet(nn.Module):
    UNIT_LAYERS: list = []
    DEFAULT_WIDTHS: dict = {}
    DEFAULT_INPUT: tuple = ()
    ARCH = ""

    def __init__(self, widths=None, input_shape=None):
        super().__init__()
        self.widths = {**self.DEFAULT_WIDTHS, **(widths or {})}
        self.input_shape = tuple(input_shape or self.DEFAULT_INPUT)
        self.heads = nn.ModuleDict()

    # ── construction helpers ──────────────────────────────────
    def _init_gates(self):
        for s in self.UNIT_LAYERS:
            self.register_buffer(f"gate_{s.name}", torch.ones(self.widths[s.name]))

    def ctor_kwargs(self):
        """Keyword arguments (besides widths) needed to rebuild this architecture."""
        return {"input_shape": self.input_shape}

    @property
    def head_hw(self):
        """Input positions per unit of the last unit layer in the head's input (channel-major flatten)."""
        raise NotImplementedError

    @property
    def head_in(self):
        return self.widths[self.UNIT_LAYERS[-1].name] * self.head_hw

    # ── heads ──────────────────────────────────────────────────
    def add_head(self, task, n_classes):
        dev = next(self.parameters()).device
        self.heads[str(task)] = nn.Linear(self.head_in, n_classes).to(dev)
        return self.heads[str(task)]

    def head(self, task):
        return self.heads[str(task)]

    def head_classes(self):
        return {int(k): h.out_features for k, h in self.heads.items()}

    # ── units, gates, BatchNorm freezing ──────────────────────
    def spec(self, name):
        for s in self.UNIT_LAYERS:
            if s.name == name:
                return s
        raise KeyError(name)

    def unit_names(self):
        return [s.name for s in self.UNIT_LAYERS]

    def sizes(self):
        return {s.name: self.widths[s.name] for s in self.UNIT_LAYERS}

    def prev_of(self, name):
        """The unit layer feeding `name`, or None for the first one."""
        names = self.unit_names()
        i = names.index(name)
        return names[i - 1] if i > 0 else None

    def set_gates(self, masks=None):
        """masks: {layer: bool array over its units}, or None for all units on."""
        for s in self.UNIT_LAYERS:
            g = getattr(self, f"gate_{s.name}")
            if masks is None:
                g.fill_(1.0)
            else:
                g.copy_(torch.as_tensor(np.asarray(masks[s.name]), dtype=g.dtype, device=g.device))

    def gates(self):
        return {s.name: getattr(self, f"gate_{s.name}").bool().cpu().numpy() for s in self.UNIT_LAYERS}

    def set_bn_frozen(self, frozen):
        """frozen: {layer: bool array}; marks the BatchNorm channels of those units as frozen."""
        for s in self.UNIT_LAYERS:
            if s.bn is not None:
                bn = getattr(self, s.bn)
                bn.frozen.copy_(torch.as_tensor(np.asarray(frozen[s.name]), dtype=torch.bool, device=bn.frozen.device))

    def _act(self, name, z):
        s = self.spec(name)
        if s.bn is not None:
            z = getattr(self, s.bn)(z)
        a = F.relu(z)
        g = getattr(self, f"gate_{name}")
        return a * (g.view(1, -1, 1, 1) if a.dim() == 4 else g.view(1, -1))

    # ── forward ────────────────────────────────────────────────
    def features(self, x):
        raise NotImplementedError

    def forward(self, x, task):
        return self.heads[str(task)](self.features(x))


class LeNet300_100(MaskableNet):
    ARCH = "lenet"
    UNIT_LAYERS = [UnitSpec("fc1", "linear", None, "fc2"), UnitSpec("fc2", "linear", None, "head")]
    DEFAULT_WIDTHS = {"fc1": 300, "fc2": 100}
    DEFAULT_INPUT = (1, 28, 28)

    def __init__(self, widths=None, input_shape=None):
        super().__init__(widths, input_shape)
        d_in = int(np.prod(self.input_shape))
        self.fc1 = nn.Linear(d_in, self.widths["fc1"])
        self.fc2 = nn.Linear(self.widths["fc1"], self.widths["fc2"])
        self._init_gates()

    @property
    def head_hw(self):
        return 1

    def features(self, x):
        x = torch.flatten(x, 1)
        x = self._act("fc1", self.fc1(x))
        return self._act("fc2", self.fc2(x))


class Conv2Net(MaskableNet):
    ARCH = "conv2net"
    UNIT_LAYERS = [UnitSpec("conv1", "conv", "bn1", "conv2"), UnitSpec("conv2", "conv", "bn2", "head")]
    DEFAULT_WIDTHS = {"conv1": 32, "conv2": 64}
    DEFAULT_INPUT = (3, 32, 32)

    def __init__(self, widths=None, input_shape=None):
        super().__init__(widths, input_shape)
        c_in = self.input_shape[0]
        w1, w2 = self.widths["conv1"], self.widths["conv2"]
        self.conv1 = nn.Conv2d(c_in, w1, 3, padding=1); self.bn1 = OwnedBatchNorm2d(w1)
        self.conv2 = nn.Conv2d(w1, w2, 3, padding=1);   self.bn2 = OwnedBatchNorm2d(w2)
        self.pool = nn.MaxPool2d(2)
        self._init_gates()

    @property
    def head_hw(self):
        return (self.input_shape[1] // 2) * (self.input_shape[2] // 2)

    def features(self, x):
        x = self._act("conv1", self.conv1(x))
        x = self._act("conv2", self.conv2(x))
        return torch.flatten(self.pool(x), 1)


class Conv6Net(MaskableNet):
    ARCH = "conv6net"
    UNIT_LAYERS = [UnitSpec("conv1", "conv", "bn1", "conv2"), UnitSpec("conv2", "conv", "bn2", "conv3"),
                   UnitSpec("conv3", "conv", "bn3", "conv4"), UnitSpec("conv4", "conv", "bn4", "conv5"),
                   UnitSpec("conv5", "conv", "bn5", "conv6"), UnitSpec("conv6", "conv", "bn6", "fc1"),
                   UnitSpec("fc1", "linear", None, "head")]
    DEFAULT_WIDTHS = {"conv1": 32, "conv2": 32, "conv3": 64, "conv4": 64, "conv5": 128, "conv6": 128, "fc1": 256}
    DEFAULT_INPUT = (3, 32, 32)

    def __init__(self, widths=None, input_shape=None, dropout=0.5):
        super().__init__(widths, input_shape)
        self.dropout = dropout
        w = self.widths
        c_in = self.input_shape[0]
        chans = [c_in, w["conv1"], w["conv2"], w["conv3"], w["conv4"], w["conv5"], w["conv6"]]
        for i in range(1, 7):
            setattr(self, f"conv{i}", nn.Conv2d(chans[i - 1], chans[i], 3, padding=1))
            setattr(self, f"bn{i}", OwnedBatchNorm2d(chans[i]))
        self.pool = nn.MaxPool2d(2)
        hw = (self.input_shape[1] // 8) * (self.input_shape[2] // 8)
        self.fc1 = nn.Linear(w["conv6"] * hw, w["fc1"])
        self.drop = nn.Dropout(dropout)
        self._init_gates()

    def ctor_kwargs(self):
        return {"input_shape": self.input_shape, "dropout": self.dropout}

    @property
    def head_hw(self):
        return 1

    def features(self, x):
        x = self.pool(self._act("conv2", self.conv2(self._act("conv1", self.conv1(x)))))
        x = self.pool(self._act("conv4", self.conv4(self._act("conv3", self.conv3(x)))))
        x = self.pool(self._act("conv6", self.conv6(self._act("conv5", self.conv5(x)))))
        x = self._act("fc1", self.fc1(torch.flatten(x, 1)))
        return self.drop(x)


MODELS = {c.ARCH: c for c in (LeNet300_100, Conv2Net, Conv6Net)}


def build(arch, widths=None, **kw):
    return MODELS[arch](widths=widths, **kw)


# ── layer geometry shared by ownership, view and scores ─────────

def in_positions(net, name):
    """
    Input entries per unit of the previous layer, for unit layer `name` (or "head"):
    conv after conv → 1 channel (kernel handled separately), linear after conv → hw flattened positions,
    linear after linear → 1.
    """
    if name == "head":
        return net.head_hw
    prev = net.prev_of(name)
    if prev is None:
        return None
    mod = getattr(net, name)
    if isinstance(mod, nn.Conv2d):
        return 1
    return mod.in_features // net.widths[prev]


def input_index(net, name, prev_units):
    """
    Indices along the input dimension (dim 1) of layer `name` (or "head" with any task's head) that belong to
    the given units of the previous layer. Channel-major flatten for linear-after-conv.
    """
    prev_units = np.asarray(prev_units, dtype=np.int64)
    hw = in_positions(net, name)
    if hw is None:
        raise ValueError(f"{name} is the first unit layer; its input is the image")
    if hw == 1:
        return prev_units
    return (prev_units[:, None] * hw + np.arange(hw)[None, :]).reshape(-1)


def default_bound(module):
    """PyTorch's default init bound for Conv2d / Linear (kaiming_uniform, a=√5): U(−1/√fan_in, 1/√fan_in)."""
    fan_in = module.weight[0].numel()
    return 1.0 / math.sqrt(fan_in)
