"""
loop.py – one task sequence: train → score → select → recover → freeze → evaluate, for every task.

For task t (1-based position in the sequence):
  0  re-initialise the free units (t > 1, cfg reinit) and add head t
  1  train the free units and head t on top of the consolidated units (HardFreeze keeps those fixed);
     every unit is active (all units are either consolidated or free), early stopping on validation loss
  2  cut out the task view (all units + head t) and score it (cfg scorer); scores of free units only are used
  3  select task t's units among the free ones (cfg alloc); assign them; zero edges the strict rule forbids
  4  recover task t with its gates own.mask(t) (cfg recovery tier)
  5  evaluate every finished task j ≤ t on its validation split with gates own.mask(j); task j's logits must be
     identical to those recorded when j finished (backward transfer exactly 0), and its frozen units must hash
     to the same digest
  6  log capacity, timings, scorer diagnostics; checkpoint
Finally, one look at every task's test split (protocol.allow_test), and a run summary.

Outputs (in out_dir): config.json, tasks.jsonl, acc_val.csv, acc_test.csv, capacity.csv, selection/
(per-task scores and kept masks), run_summary.json, checkpoint.pt, test_access.jsonl.
"""

import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import allocate, checkpoint, data, metrics, protocol, scores
from .models import build
from .ownership import Ownership, capacity, check_strict, reinit_free, unit_params, zero_back_edges
from .protect import HardFreeze, digest
from .recovery import recover, ridge_probe
from .train import evaluate, fit, predict
from .view import extract, lift


def seed_everything(seed, deterministic=False):
    """deterministic: also use repeatable GPU kernels, so that runs with the same seed on the same GPU model train
    the same network (a little slower). Operations without a repeatable version only give a warning."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # read when the first CUDA matmul runs
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(name):
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (torch.device, Path)):
        return str(o)
    raise TypeError(type(o))


class Run:
    def __init__(self, cfg, out_dir, log=print):
        self.cfg, self.out = cfg, Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "selection").mkdir(exist_ok=True)
        self.log = log
        protocol.set_log_dir(self.out)
        self.device = pick_device(cfg["device"])
        seed_everything(cfg["seed"], cfg.get("deterministic", False))
        self.bench = data.load_benchmark(cfg)
        tasks = self.bench.tasks
        if cfg.get("only_tasks"):
            tasks = [tasks[j - 1] for j in cfg["only_tasks"]]
        self.tasks = tasks
        self.net = build(cfg["model"], input_shape=self.bench.input_shape).to(self.device)
        self.own = Ownership.from_net(self.net)
        self.gen = torch.Generator().manual_seed(cfg["seed"])
        T = len(tasks)
        self.A_val = np.full((T, T), np.nan)
        self.ref_logits, self.ref_digest = {}, {}
        self.records = []
        with open(self.out / "config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, default=_json)

    # ── loaders ─────────────────────────────────────────────────
    def loaders(self, td, seed):
        c, dev, b = self.cfg, self.device, self.bench
        tr = c["train"]
        return {
            "train": data.loader(td.train, b, tr["batch_size"], True, dev, seed),
            "train_plain": data.loader(td.train, b, c["eval_batch"], False, dev, seed, augment=False,
                                       max_samples=c["calib_samples"]),
            "val": data.loader(td.val, b, c["eval_batch"], False, dev, seed),
        }

    # ── one task ────────────────────────────────────────────────
    def run_task(self, pos, td):
        c, net, own, log = self.cfg, self.net, self.own, self.log
        t = pos + 1                                    # head key / owner id
        rec = dict(task=t, classes=td.classes, n_train=len(td.train), n_val=len(td.val))
        seed = c["seed"] * 1000 + t
        L = self.loaders(td, seed)
        log(f"\n=== task {t}/{len(self.tasks)}: classes {td.classes} "
            f"({len(td.train)} train, {len(td.val)} val) ===")

        # 0 – fresh free units and a new head
        if t > 1 and c["reinit"]:
            reinit_free(net, own, self.gen)
        net.add_head(t, td.n_classes)
        consolidated = own.consolidated()
        before = digest(net, consolidated)

        # 1 – train free units + head t
        t0 = time.time()
        net.set_gates(None)
        prot = HardFreeze(net, consolidated)
        params = [p for n, p in net.named_parameters() if not n.startswith("heads.")] + list(net.head(t).parameters())
        tc = c["train"]
        opt = torch.optim.Adam(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=tc["plateau_factor"],
                                                           patience=tc["plateau_patience"])
        best, hist, seen = fit(net, t, L["train"], L["val"], opt, tc["max_epochs"], tc["patience"],
                               monitor="val_loss", scheduler=sched, protector=prot, log=log,
                               max_batches=tc.get("max_batches"))
        rec["train"] = dict(epochs=len(hist), samples=seen, seconds=round(time.time() - t0, 2),
                            best_val_loss=best["val_loss"], frozen_drift=prot.max_drift())
        if digest(net, consolidated) != before:
            raise RuntimeError(f"task {t}: consolidated units changed during training (drift "
                               f"{prot.max_drift():.3g})")
        rec["val_acc_dense"] = evaluate(net, t, L["val"])[1]
        log(f"  trained: val acc {rec['val_acc_dense']:.2f} with all units")

        # 2 – score
        t0 = time.time()
        free = own.free()
        view = extract(net, own.all_units(), tasks=[t])
        ctx = scores.ScoreContext(task=t, device=self.device, calib=L["train_plain"], pg=L["val"], seed=seed,
                                  pgi=c["pgi"], extra=dict(c.get("scorer_extra") or {}))
        raw = lift(scores.get(c["scorer"])(view, ctx), view, net.sizes())
        raw = {n: raw[n] for n in net.unit_names()}            # forward layer order
        rec["score_seconds"] = round(time.time() - t0, 3)
        rec["scorer_info"] = ctx.info

        # 3 – select
        t0 = time.time()
        a = c["alloc"]
        if a["mode"] == "budget":
            keep, short = allocate.budget(raw, free, net.sizes(), a["rho"], a.get("layers"))
        elif a["mode"] == "counts":
            keep, short = allocate.by_counts(raw, free, a["counts"])
        elif a["mode"] == "asfs_grid":
            keep, rec["grid"] = self._grid(t, td, L, raw, free)
            short = {}
        else:
            raise ValueError(f"unknown alloc mode {a['mode']!r}")
        rec["select_seconds"] = round(time.time() - t0, 3)
        rec["kept"] = {n: int(k.sum()) for n, k in keep.items()}
        rec["shortfall"] = short
        if short:
            log(f"  capacity exhausted: short by {short}")
        own.assign(t, keep)
        zero_back_edges(net, own)
        np.savez_compressed(self.out / "selection" / f"task{t}.npz",
                            **{f"score__{n}": s for n, s in raw.items()},
                            **{f"keep__{n}": k for n, k in keep.items()})

        net.set_gates(own.mask(t))
        rec["val_acc_selected"] = evaluate(net, t, L["val"])[1]
        log(f"  selected {rec['kept']}: val acc {rec['val_acc_selected']:.2f} before recovery")

        # 4 – recover
        rec["recovery"] = recover(c["recovery"]["tier"], net, own, t, L, c["recovery"], log)
        zero_back_edges(net, own)
        log(f"  recovered ({c['recovery']['tier']}): val acc {rec['recovery']['val_acc']:.2f}")

        # 5 – freeze and evaluate every finished task
        net.set_bn_frozen(own.consolidated())
        for p in net.head(t).parameters():
            p.requires_grad_(False)
        strict = check_strict(net, own)
        if strict != 0.0:
            raise RuntimeError(f"task {t}: a forbidden edge carries weight {strict:.3g}")
        for j in range(1, t + 1):
            Lj = L["val"] if j == t else self._val_loader(j)
            net.set_gates(own.mask(j))
            logits, y = predict(net, j, Lj)
            self.A_val[t - 1, j - 1] = 100.0 * float((logits.argmax(1) == y).float().mean())
            if j == t:
                self.ref_logits[j] = logits.cpu()
                self.ref_digest[j] = digest(net, own.owned_by(j))
            else:
                drift = float((logits.cpu() - self.ref_logits[j]).abs().max())
                rec.setdefault("bwt_logit_drift", {})[str(j)] = drift
                if self.ref_digest[j] != digest(net, own.owned_by(j)):
                    raise RuntimeError(f"task {t}: units of task {j} changed")
        log("  val acc row: " + " ".join(f"{v:6.2f}" for v in self.A_val[t - 1, :t]))

        # 6 – log
        rec["capacity"] = capacity(net, own)
        rec["view_params_backbone"] = metrics.backbone_params(extract(net, own.mask(t), tasks=[t]))
        rec["epochs_total"] = rec["train"]["epochs"] + rec["recovery"]["epochs"]
        rec["o_retrain_samples"] = rec["recovery"]["samples"] / max(rec["train"]["samples"], 1)
        self.records.append(rec)
        with open(self.out / "tasks.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=_json) + "\n")
        if c["checkpoint"]:
            checkpoint.save(self.out / "checkpoint.pt", net, own, c)

    def _val_loader(self, j):
        td = self.tasks[j - 1]
        return data.loader(td.val, self.bench, self.cfg["eval_batch"], False, self.device, 0)

    def _grid(self, t, td, L, raw, free):
        a = self.cfg["alloc"]
        consolidated = self.own.consolidated()

        def evaluate_keep(keep):
            gates = {n: consolidated[n] | keep[n] for n in keep}
            return ridge_probe(self.net, t, gates, L["train_plain"], L["val"], td.n_classes, a["lambdas"],
                               a.get("probe_batches"))

        def new_params(keep):
            owner = {n: o.copy() for n, o in self.own.owner.items()}
            for n, k in keep.items():
                owner[n][k] = t
            up = unit_params(self.net, owner)
            return int(sum(up[n][keep[n]].sum() for n in keep))

        keep, taus, table = allocate.asfs_grid(raw, free, self.net.sizes(), a["rho"], evaluate_keep, new_params,
                                               a["grid"], a["tol"], a.get("layers"))
        return keep, dict(taus=taus, candidates=len(table), table=table)

    # ── the sequence ────────────────────────────────────────────
    def run(self):
        t_start = time.time()
        for pos, td in enumerate(self.tasks):
            self.run_task(pos, td)
        T = len(self.tasks)
        summary = dict(n_tasks=T, scorer=self.cfg["scorer"], alloc=self.cfg["alloc"]["mode"],
                       tier=self.cfg["recovery"]["tier"], seed=self.cfg["seed"], model=self.cfg["model"],
                       benchmark=self.cfg["benchmark"], device=str(self.device))
        summary["acc_val"] = metrics.acc(self.A_val)
        summary["bwt_val"] = metrics.bwt(self.A_val)
        summary["max_bwt_logit_drift"] = max([max(r.get("bwt_logit_drift", {0: 0.0}).values())
                                              for r in self.records] + [0.0])
        summary["per_task"] = [dict(task=r["task"], dense=r["val_acc_dense"], selected=r["val_acc_selected"],
                                    recovered=r["recovery"]["val_acc"], kept=r["kept"],
                                    train_epochs=r["train"]["epochs"], recovery_epochs=r["recovery"]["epochs"],
                                    o_retrain_samples=r["o_retrain_samples"], score_seconds=r["score_seconds"],
                                    select_seconds=r["select_seconds"]) for r in self.records]
        final_cap = self.records[-1]["capacity"]
        summary["capacity_units"] = {r["layer"]: r["used_units"] / r["units"] for r in final_cap}
        summary["capacity_params"] = (sum(r["used_params"] for r in final_cap) /
                                      sum(r["total_params"] for r in final_cap))
        self._write_csv("acc_val.csv", self.A_val)
        self._write_capacity()
        if self.cfg["test"]:
            summary.update(self._test())
        summary["minutes"] = round((time.time() - t_start) / 60, 2)
        with open(self.out / "run_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=_json)
        self.log(f"\nACC (val) {summary['acc_val']:.2f}  BWT (val) {summary['bwt_val']:.4f}"
                 + (f"  ACC (test) {summary['acc_test']:.2f}" if "acc_test" in summary else ""))
        return summary

    def _test(self):
        accs, views = [], []
        with protocol.allow_test("final evaluation of the finished sequence"):
            for j, td in enumerate(self.tasks, start=1):
                test = td.test
                self.net.set_gates(self.own.mask(j))
                L = data.loader(test, self.bench, self.cfg["eval_batch"], False, self.device, 0)
                accs.append(evaluate(self.net, j, L)[1])
                v = extract(self.net, self.own.mask(j), tasks=[j])
                views.append(dict(task=j, params_backbone=metrics.backbone_params(v),
                                  params_head=metrics.count_params(v.head(j)), flops=metrics.count_flops(v, j)))
        self._write_csv("acc_test.csv", np.array([accs]))
        dense = build(self.cfg["model"], input_shape=self.bench.input_shape)
        dense.add_head(1, self.tasks[0].n_classes)
        return dict(acc_test=float(np.mean(accs)), acc_test_per_task=accs, task_views=views,
                    dense_flops=metrics.count_flops(dense, 1), dense_params_backbone=metrics.backbone_params(dense))

    def _write_csv(self, name, A):
        with open(self.out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["after_task"] + [f"task{j + 1}" for j in range(A.shape[1])])
            for i, row in enumerate(A):
                w.writerow([i + 1] + ["" if np.isnan(v) else f"{v:.4f}" for v in row])

    def _write_capacity(self):
        with open(self.out / "capacity.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["after_task", "layer", "units", "used_units", "free", "used_params", "total_params"])
            for r in self.records:
                for c in r["capacity"]:
                    w.writerow([r["task"], c["layer"], c["units"], c["used_units"], c["free"], c["used_params"],
                                c["total_params"]])


def run_sequence(cfg, out_dir, log=print):
    return Run(cfg, out_dir, log).run()
