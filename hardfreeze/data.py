"""
data.py – task sequences (Split-MNIST, Split-CIFAR-10, Split-CIFAR-100, synthetic) and batch iterators.

A benchmark is a list of TaskData. Task t holds the classes class_order[(t−1)·C : t·C], with labels remapped to
0 … C−1 (one head per task). Each task's official training images are split, per class and seeded, into train and
validation; the validation split drives early stopping, recovery, the ASF-S threshold grid and the PG1 samples.
The task's slice of the official test set is reachable only through protocol.allow_test.

Loaders keep the whole split on the device as uint8 and yield normalised (x, y) batches. CIFAR training batches
get the paper's augmentation (App. C: flip, crop 32 pad 4, colour jitter (0.2, 0.2, 0.2, 0.1), rotation 15°),
implemented per sample on the device; ported from ASF-S studies/cifar10-repro/data.py, where it was tested
against torchvision. MNIST is not augmented (the paper only normalises it).

The data root is cfg data_root, else $HF_DATA, else <repo>/data. torchvision downloads on first use.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import protocol

REPO = Path(__file__).resolve().parent.parent

STATS = {
    "mnist": ((0.1307,), (0.3081,)),                                          # paper App. C
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),          # paper App. C
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),         # standard CIFAR-100 statistics
}
JITTER = dict(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
ROTATION = 15.0
CROP_PAD = 4


@dataclass
class Split:
    images: np.ndarray          # uint8, (N, H, W) or (N, H, W, C)
    labels: np.ndarray          # int64, task-local labels 0 … C−1
    name: str = ""

    def __len__(self):
        return len(self.labels)


@dataclass
class TaskData:
    task: int                   # 1-based position in the sequence
    classes: list               # original class ids, in head order
    train: Split
    val: Split
    _test: Split = field(repr=False, default=None)

    @property
    def n_classes(self):
        return len(self.classes)

    @property
    def test(self):
        return protocol.guarded(f"task {self.task} test", self._test)


@dataclass
class Benchmark:
    name: str
    dataset: str                # key into STATS, or "synthetic"
    tasks: list
    input_shape: tuple
    mean: tuple
    std: tuple
    augment: bool


# ── loading ─────────────────────────────────────────────────────

def data_root(cfg_root=None):
    return Path(cfg_root or os.environ.get("HF_DATA") or REPO / "data").expanduser()


def _load_torchvision(dataset, root):
    from torchvision import datasets
    cls = {"mnist": datasets.MNIST, "cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[dataset]
    out = []
    for train in (True, False):
        ds = cls(str(root), train=train, download=True)
        x = ds.data.numpy() if torch.is_tensor(ds.data) else np.asarray(ds.data)
        y = ds.targets.numpy() if torch.is_tensor(ds.targets) else np.asarray(ds.targets)
        out.append((x.astype(np.uint8), y.astype(np.int64)))
    return out


def _split_train_val(labels, classes, val_fraction, rng):
    """Per class: shuffle (seeded), the first round(val_fraction · n_c) go to validation."""
    tr, va = [], []
    for c in classes:
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_val = int(round(val_fraction * len(idx)))
        va.append(idx[:n_val]); tr.append(idx[n_val:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


def _make_tasks(xtr, ytr, xte, yte, order, n_tasks, cpt, val_fraction, seed):
    rng = np.random.default_rng(seed)
    tasks = []
    for t in range(n_tasks):
        classes = [int(c) for c in order[t * cpt:(t + 1) * cpt]]
        remap = np.full(int(max(order)) + 1, -1, np.int64)
        remap[classes] = np.arange(len(classes))
        tr, va = _split_train_val(ytr, classes, val_fraction, rng)
        te = np.flatnonzero(np.isin(yte, classes))
        tasks.append(TaskData(task=t + 1, classes=classes,
                              train=Split(xtr[tr], remap[ytr[tr]], f"t{t + 1}-train"),
                              val=Split(xtr[va], remap[ytr[va]], f"t{t + 1}-val"),
                              _test=Split(xte[te], remap[yte[te]], f"t{t + 1}-test")))
    return tasks


def load_benchmark(cfg):
    """cfg: the run config dict (keys: benchmark, n_tasks, classes_per_task, val_fraction, seed, data_root, …)."""
    name = cfg["benchmark"]
    if name == "synthetic":
        kw = dict(n_tasks=cfg["n_tasks"], classes_per_task=cfg["classes_per_task"],
                  val_fraction=cfg["val_fraction"], seed=cfg["seed"])
        kw.update(cfg.get("synthetic") or {})        # synthetic.seed, if given, fixes the data across run seeds
        return synthetic_benchmark(**kw)
    dataset = {"split_mnist": "mnist", "split_cifar10": "cifar10", "split_cifar100": "cifar100"}[name]
    (xtr, ytr), (xte, yte) = _load_torchvision(dataset, data_root(cfg.get("data_root")))
    n_cls = int(ytr.max()) + 1
    order = np.arange(n_cls)
    if cfg.get("class_order_seed") is not None:
        order = np.random.default_rng(cfg["class_order_seed"]).permutation(n_cls)
    T, cpt = cfg["n_tasks"], cfg["classes_per_task"]
    if T * cpt > n_cls:
        raise ValueError(f"{T} tasks × {cpt} classes > {n_cls} classes in {dataset}")
    tasks = _make_tasks(xtr, ytr, xte, yte, order, T, cpt, cfg["val_fraction"], cfg["seed"])
    shape = (1, 28, 28) if dataset == "mnist" else (3, 32, 32)
    mean, std = STATS[dataset]
    return Benchmark(name, dataset, tasks, shape, mean, std, augment=dataset != "mnist" and cfg.get("augment", True))


def synthetic_benchmark(n_tasks=2, classes_per_task=5, n_train=200, n_test=100, val_fraction=0.25,
                        image_shape=(1, 8, 8), noise=0.9, seed=0):
    """
    Small learnable but noisy image tasks for tests and CPU smoke runs: each class is a fixed random prototype
    plus Gaussian noise, clipped to uint8. `noise` sets how many samples a small model gets wrong.
    """
    rng = np.random.default_rng(seed)
    image_shape = tuple(int(v) for v in image_shape)
    C = n_tasks * classes_per_task
    hw = image_shape[1:]
    shape_nhwc = hw if image_shape[0] == 1 else hw + (image_shape[0],)
    protos = rng.random((C,) + shape_nhwc)

    def make(n_per_class):
        xs, ys = [], []
        for c in range(C):
            x = protos[c] + noise * rng.standard_normal((n_per_class,) + shape_nhwc) * 0.5
            xs.append(np.clip(x * 255, 0, 255).astype(np.uint8)); ys.append(np.full(n_per_class, c, np.int64))
        return np.concatenate(xs), np.concatenate(ys)

    (xtr, ytr), (xte, yte) = make(n_train), make(n_test)
    tasks = _make_tasks(xtr, ytr, xte, yte, np.arange(C), n_tasks, classes_per_task, val_fraction, seed)
    return Benchmark("synthetic", "synthetic", tasks, tuple(image_shape), (0.5,) * image_shape[0],
                     (0.25,) * image_shape[0], augment=False)


# ── device augmentation (CIFAR; ported from ASF-S studies/cifar10-repro/data.py) ──

def _gray(x):
    return (0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _blend(a, b, ratio):
    return (ratio * a + (1 - ratio) * b).clamp(0, 1)


def _rgb2hsv(x):
    r, g, b = x.unbind(1)
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    crd = torch.where(eqc, ones, cr)
    rc, gc, bc = (maxc - r) / crd, (maxc - g) / crd, (maxc - b) / crd
    hr = (maxc == r) * (bc - gc)
    hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
    hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
    h = torch.fmod((hr + hg + hb) / 6.0 + 1.0, 1.0)
    return torch.stack((h, s, maxc), 1)


def _hsv2rgb(x):
    h, s, v = x.unbind(1)
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.to(torch.int64) % 6
    p = (v * (1 - s)).clamp(0, 1)
    q = (v * (1 - s * f)).clamp(0, 1)
    t = (v * (1 - s * (1 - f))).clamp(0, 1)
    mask = i.unsqueeze(1) == torch.arange(6, device=x.device).view(1, -1, 1, 1)
    a1 = torch.stack((v, q, p, p, t, v), 1)
    a2 = torch.stack((t, v, v, q, p, p), 1)
    a3 = torch.stack((p, p, t, v, v, q), 1)
    return torch.stack([(mask * a).sum(1) for a in (a1, a2, a3)], 1)


def _uniform(n, lo, hi, device, gen):
    return torch.rand(n, device=device, generator=gen) * (hi - lo) + lo


def hflip(x, flip):
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)


def crop(x, oy, ox, pad=CROP_PAD):
    B, _, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    rows = (oy.view(B, 1) + torch.arange(H, device=x.device)).view(B, 1, H, 1)
    cols = (ox.view(B, 1) + torch.arange(W, device=x.device)).view(B, 1, 1, W)
    bi = torch.arange(B, device=x.device).view(B, 1, 1, 1)
    ci = torch.arange(x.shape[1], device=x.device).view(1, -1, 1, 1)
    return xp[bi, ci, rows, cols]


def adjust_brightness(x, f):
    return (x * f.view(-1, 1, 1, 1)).clamp(0, 1)


def adjust_contrast(x, f):
    return _blend(x, _gray(x).mean((1, 2, 3), keepdim=True), f.view(-1, 1, 1, 1))


def adjust_saturation(x, f):
    return _blend(x, _gray(x), f.view(-1, 1, 1, 1))


def adjust_hue(x, f):
    hsv = _rgb2hsv(x)
    return _hsv2rgb(torch.stack(((hsv[:, 0] + f.view(-1, 1, 1)) % 1.0, hsv[:, 1], hsv[:, 2]), 1))


def rotate(x, deg):
    a = deg * math.pi / 180
    cos, sin, zero = torch.cos(a), torch.sin(a), torch.zeros_like(a)
    theta = torch.stack((torch.stack((cos, -sin, zero), 1), torch.stack((sin, cos, zero), 1)), 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


JITTER_OPS = [adjust_brightness, adjust_contrast, adjust_saturation, adjust_hue]


def color_jitter(x, factors, order):
    B = x.shape[0]
    for r in range(4):
        out = x
        for k, (op, f) in enumerate(zip(JITTER_OPS, factors)):
            sel = order[:, r] == k
            if sel.any():
                out = torch.where(sel.view(B, 1, 1, 1), op(x, f), out)
        x = out
    return x


def gpu_augment(x, gen=None):
    """x: (B, 3, 32, 32) float in [0, 1] → augmented batch (every random parameter drawn per sample)."""
    B, dev, j = x.shape[0], x.device, JITTER
    x = hflip(x, torch.rand(B, device=dev, generator=gen) < 0.5)
    x = crop(x, *(torch.randint(0, 2 * CROP_PAD + 1, (B,), device=dev, generator=gen) for _ in range(2)))
    factors = [_uniform(B, 1 - j["brightness"], 1 + j["brightness"], dev, gen),
               _uniform(B, 1 - j["contrast"], 1 + j["contrast"], dev, gen),
               _uniform(B, 1 - j["saturation"], 1 + j["saturation"], dev, gen),
               _uniform(B, -j["hue"], j["hue"], dev, gen)]
    order = torch.rand(B, 4, device=dev, generator=gen).argsort(1)
    x = color_jitter(x, factors, order)
    return rotate(x, _uniform(B, -ROTATION, ROTATION, dev, gen))


# ── loaders ─────────────────────────────────────────────────────

class TensorLoader:
    """Iterates a Split held on the device. Yields normalised (x (B, C, H, W) float, y (B,) long)."""

    def __init__(self, split, bench, batch_size, train, device, seed=0, augment=None, max_samples=None):
        x = torch.from_numpy(split.images)
        x = x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 3, 1, 2)
        y = torch.from_numpy(split.labels)
        if max_samples is not None and len(y) > max_samples:
            keep = torch.from_numpy(np.sort(np.random.default_rng(seed).permutation(len(y))[:max_samples]))
            x, y = x[keep], y[keep]
        self.x, self.y = x.contiguous().to(device), y.to(device)
        self.bs, self.train, self.device = batch_size, train, torch.device(device)
        self.augment = bench.augment if augment is None else augment
        self.mean = torch.tensor(bench.mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(bench.std, device=device).view(1, -1, 1, 1)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.y) / self.bs)

    def __iter__(self):
        n = len(self.y)
        order = (torch.randperm(n, device=self.device, generator=self.gen) if self.train
                 else torch.arange(n, device=self.device))
        for i in range(0, n, self.bs):
            idx = order[i:i + self.bs]
            x = self.x[idx].float().div_(255)
            if self.train and self.augment:
                x = gpu_augment(x, self.gen)
            yield (x - self.mean) / self.std, self.y[idx]


def loader(split, bench, batch_size, train, device, seed=0, augment=None, max_samples=None):
    return TensorLoader(split, bench, batch_size, train, device, seed, augment, max_samples)
