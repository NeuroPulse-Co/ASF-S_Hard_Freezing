"""End-to-end task sequences on synthetic images (CPU, seconds)."""

import json

import numpy as np
import pytest
import torch

from hardfreeze import config
from hardfreeze.checkpoint import load_supernet, load_task_model
from hardfreeze.loop import run_sequence
from hardfreeze.protocol import TestAccessError
from hardfreeze.view import check_equivalence


def _cfg(model="lenet", **over):
    shape = [1, 8, 8] if model == "lenet" else [3, 8, 8]
    base = dict(benchmark="synthetic", n_tasks=2, classes_per_task=5, val_fraction=0.25, model=model,
                device="cpu", synthetic=dict(n_train=120, n_test=40, image_shape=shape, noise=3.0, seed=0),
                train=dict(max_epochs=4, patience=3, batch_size=64), pgi=dict(S_min=2),
                recovery=dict(tier="R1", max_epochs=3, patience=2), calib_samples=300)
    cfg = config.load(None, base=config.DEFAULTS)
    config.deep_update(cfg, base)
    for k, v in over.items():
        config.set_dotted(cfg, k.replace("__", "."), v)
    cfg["train"].setdefault("lr", 1e-3)
    return cfg


def test_deterministic_option(tmp_path):
    """deterministic=true switches repeatable kernels on, and two runs with one seed then agree exactly."""
    old = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
           torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    try:
        a, b = (run_sequence(_cfg("conv2net", scorer="l1", deterministic=True), tmp_path / n, log=lambda *_: None)
                for n in "ab")
        assert torch.backends.cudnn.deterministic and torch.are_deterministic_algorithms_enabled()
        assert a["acc_val"] == b["acc_val"] and a["per_task"][0]["dense"] == b["per_task"][0]["dense"]
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old[:2]
        torch.use_deterministic_algorithms(old[2], warn_only=old[3])


@pytest.mark.parametrize("model,scorer,tier", [
    ("lenet", "pgi_aligned", "R1"),
    ("lenet", "l1", "R1_ridge"),
    ("lenet", "taylor", "R3"),
    ("conv2net", "pgi_aligned", "R2"),
    ("conv2net", "pgi_cos", "R3"),
    ("conv2net", "random", "R0"),
    ("lenet", "pgi_literal", "R1"),
    ("conv2net", "pgi_randdir", "R1"),
    ("conv2net", "pgi_aligned_w1", "R0"),
])
def test_sequence_invariants(tmp_path, model, scorer, tier):
    cfg = _cfg(model, scorer=scorer, recovery__tier=tier)
    s = run_sequence(cfg, tmp_path, log=lambda *_: None)
    assert s["bwt_val"] == 0.0 and s["max_bwt_logit_drift"] == 0.0
    recs = [json.loads(l) for l in (tmp_path / "tasks.jsonl").read_text().splitlines()]
    assert [r["task"] for r in recs] == [1, 2]
    rho = cfg["alloc"]["rho"]
    for r in recs:
        assert r["train"]["frozen_drift"] == 0.0
        for n, k in r["kept"].items():
            assert k == round(rho * {c["layer"]: c["units"] for c in r["capacity"]}[n])
    # every unit owned once, task masks nested
    net, own, _ = load_supernet(tmp_path / "checkpoint.pt")
    m1, m2 = own.mask(1), own.mask(2)
    assert all((m1[n] <= m2[n]).all() for n in m1)
    # the compact task model equals the gated supernetwork
    x = torch.randn((5,) + tuple(net.input_shape))
    for t in (1, 2):
        v = load_task_model(tmp_path / "checkpoint.pt", t)
        assert check_equivalence(net, v, own.mask(t), t, x) < 1e-5
    access = (tmp_path / "test_access.jsonl").read_text().splitlines()
    assert len(access) == 2                                 # one look per task, at the end


def test_asfs_grid_mode_runs(tmp_path):
    cfg = _cfg("lenet", alloc__mode="asfs_grid", alloc__grid=[0.2, 0.5, 0.8], alloc__probe_batches=2)
    s = run_sequence(cfg, tmp_path, log=lambda *_: None)
    assert s["bwt_val"] == 0.0
    rec = json.loads((tmp_path / "tasks.jsonl").read_text().splitlines()[0])
    assert rec["grid"]["candidates"] == 9


def test_test_split_is_guarded(tmp_path):
    from hardfreeze import data
    b = data.load_benchmark(_cfg())
    with pytest.raises(TestAccessError):
        _ = b.tasks[0].test
