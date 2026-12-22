"""
checkpoint.py – saving the supernetwork and loading the model of one task.

A checkpoint holds the full-width supernetwork (every task's units and heads), the ownership vectors and the run
config. load_task_model(path, t) rebuilds the supernetwork and cuts out the compact model of task t
(view.extract with own.mask(t) and head t): only the weights task t needs, physically smaller.
"""

import torch

from .models import build
from .ownership import Ownership
from .view import extract


def save(path, net, own, cfg=None, extra=None):
    torch.save({"arch": net.ARCH, "widths": net.widths, "ctor": net.ctor_kwargs(),
                "heads": net.head_classes(), "state_dict": net.state_dict(),
                "owner": own.state_dict(), "config": cfg, "extra": extra or {}}, path)


def load_supernet(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = build(ck["arch"], widths=ck["widths"], **ck["ctor"]).to(device)
    for t, c in sorted(ck["heads"].items()):
        net.add_head(t, c)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, Ownership.from_state_dict(ck["owner"]), ck


def load_task_model(path, task, device="cpu"):
    """The compact model task `task` runs at inference: units with owner in [1, task] and head `task`."""
    net, own, _ = load_supernet(path, device)
    return extract(net, own.mask(task), tasks=[task])
