"""
train.py – one-epoch training, evaluation and the early-stopping loop for one task.

Ported from ASF-S studies/cifar10-repro/asfs/train.py, with three additions for continual learning:
  * every call takes the task id (the head to use);
  * a Protector wraps every optimiser step (before_step / after_step), which is how consolidated units stay
    fixed (protect.HardFreeze);
  * counters for samples seen, used for the retraining-overhead metric.
"""

import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .protect import NoProtection


def set_train_mode(net, bn_eval=False):
    """net.train(), optionally keeping every BatchNorm in eval mode (running statistics frozen)."""
    net.train()
    if bn_eval:
        for m in net.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def train_epoch(net, task, loader, opt, protector=None, bn_eval=False, max_batches=None):
    protector = protector or NoProtection()
    set_train_mode(net, bn_eval)
    total_loss = correct = n = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logits = net(x, task)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        protector.before_step()
        opt.step()
        protector.after_step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / max(n, 1), 100.0 * correct / max(n, 1), n


@torch.no_grad()
def predict(net, task, loader):
    """(logits, labels) over a whole loader, eval mode."""
    was = net.training
    net.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(net(x, task)); ys.append(y)
    net.train(was)
    return torch.cat(out), torch.cat(ys)


@torch.no_grad()
def evaluate(net, task, loader):
    logits, y = predict(net, task, loader)
    return F.cross_entropy(logits, y).item(), 100.0 * (logits.argmax(1) == y).float().mean().item()


def fit(net, task, train_loader, val_loader, opt, max_epochs, patience, monitor="val_loss", scheduler=None,
        protector=None, log=print, bn_eval=False, max_batches=None):
    """
    Train head `task` (and whatever parameters `opt` holds) until `monitor` stops improving for `patience`
    epochs or max_epochs is reached, then restore the best weights.
    monitor: "val_loss" (lower is better) or "val_acc" (higher is better).
    scheduler: ReduceLROnPlateau, stepped on the validation loss.
    Returns (best record, history, samples seen).
    """
    sign = 1 if monitor == "val_loss" else -1
    best_score, best_state, best = float("inf"), None, None
    history, bad, seen = [], 0, 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, n = train_epoch(net, task, train_loader, opt, protector, bn_eval, max_batches)
        seen += n
        va_loss, va_acc = evaluate(net, task, val_loader)
        if scheduler is not None:
            scheduler.step(va_loss)
        rec = dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc,
                   lr=opt.param_groups[0]["lr"], seconds=time.time() - t0)
        history.append(rec)
        score = sign * rec[monitor]
        improved = score < best_score
        if improved:
            best_score, best, bad = score, rec, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
        log(f"    ep {epoch:3d}  train {tr_loss:.4f}/{tr_acc:5.2f}  val {va_loss:.4f}/{va_acc:5.2f}"
            f"  lr {rec['lr']:.1e}  {rec['seconds']:.1f}s{'  *' if improved else ''}")
        if bad >= patience:
            log(f"    early stop: no {monitor} improvement for {patience} epochs")
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return best, history, seen
