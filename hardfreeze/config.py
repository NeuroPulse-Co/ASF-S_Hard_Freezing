"""
config.py – run configuration: defaults, YAML files and command-line overrides.

A run config is a nested dict. load(path, overrides) starts from DEFAULTS, applies the model's training
hyperparameters (paper Table 3) unless the file sets them, merges the YAML file, then applies overrides given as
"dotted.key=value" strings (values parsed as YAML, so 1e-3, true and [a, b] work).
"""

import copy

import yaml

# Paper Table 3 (training) and App. C; early-stopping patience is an assumption kept from the W1 reproduction.
TRAIN_BY_MODEL = {
    "lenet":    dict(lr=1.2e-3, weight_decay=1e-4, batch_size=60,  max_epochs=50,  patience=15, plateau_patience=10),
    "conv2net": dict(lr=2e-4,   weight_decay=5e-4, batch_size=128, max_epochs=100, patience=15, plateau_patience=10),
    "conv6net": dict(lr=3e-4,   weight_decay=5e-4, batch_size=128, max_epochs=100, patience=15, plateau_patience=10),
}

DEFAULTS = {
    "benchmark": "split_mnist",        # split_mnist | split_cifar10 | split_cifar100 | synthetic
    "n_tasks": 2,
    "classes_per_task": 5,
    "class_order_seed": None,          # None = natural class order
    "only_tasks": None,                # e.g. [3]: run only these tasks, from scratch (FWT reference runs)
    "val_fraction": 0.1,
    "augment": True,                   # CIFAR only
    "model": "lenet",                  # lenet | conv2net | conv6net
    "seed": 42,
    "deterministic": False,            # repeatable GPU kernels: same seed + same GPU model = same network
    "device": "auto",
    "data_root": None,
    "reinit": True,                    # re-initialise released units at the start of each task
    "train": {"plateau_factor": 0.1, "max_batches": None},
    "scorer": "pgi_aligned",
    "scorer_extra": {"taylor_batches": 20},
    "calib_samples": 2560,             # un-augmented train samples for data-driven scorers / ridge
    "pgi": {"S_max": 50, "S_min": 10, "sigma": "median", "alpha": 0.5, "eps": 1e-6, "k": 4, "min_classes": 3},
    "alloc": {
        "mode": "budget",              # budget | counts | asfs_grid
        "rho": None,                   # None = 1 / n_tasks
        "layers": None,                # None = every unit layer is pruned; else only these
        "counts": None,                # mode counts: {layer: k}
        "grid": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "tol": 0.25,
        "lambdas": [1e-3, 1e-2, 1e-1, 1.0, 10.0],
        "probe_batches": 20,
    },
    "recovery": {"tier": "R1", "lr": 1e-4, "max_epochs": 100, "patience": 10, "bn_batches": 50,
                 "ridge_batches": 40, "lambdas": [1e-3, 1e-2, 1e-1, 1.0, 10.0], "max_batches": None},
    "eval_batch": 1000,
    "test": True,                      # final single look at every task's test split
    "checkpoint": True,
    "synthetic": {},                   # kwargs for data.synthetic_benchmark
}


def deep_update(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def set_dotted(cfg, key, value):
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def load(path=None, overrides=(), base=None):
    cfg = copy.deepcopy(base or DEFAULTS)
    file_cfg = {}
    if path:
        with open(path, encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
    deep_update(cfg, file_cfg)
    for ov in overrides:
        k, _, v = ov.partition("=")
        set_dotted(cfg, k.strip(), yaml.safe_load(v))
    model_train = TRAIN_BY_MODEL[cfg["model"]]
    user_train = {**file_cfg.get("train", {}), **{k.split(".", 1)[1]: None for k in
                                                  (o.partition("=")[0] for o in overrides) if k.startswith("train.")}}
    for k, v in model_train.items():
        if k not in user_train:
            cfg["train"][k] = v
    if cfg["alloc"]["rho"] is None:
        cfg["alloc"]["rho"] = 1.0 / cfg["n_tasks"]
    return cfg
