"""Closed-form ridge head (recovery.ridge_fit)."""

import pytest
import torch

from hardfreeze.recovery import ridge_fit

LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def problem(n, d, live):
    """n samples, d features of which only the first `live` are not zero, 5 classes."""
    g = torch.Generator().manual_seed(0)
    X = torch.zeros(n + 100, d, dtype=torch.float64)
    X[:, :live] = torch.rand(n + 100, live, generator=g, dtype=torch.float64)
    y = (X[:, :live] @ torch.randn(live, 5, generator=g, dtype=torch.float64)).argmax(1)
    return X[:n], y[:n], 5, LAMBDAS, X[n:], y[n:]


def no_convergence(*a, **k):
    raise torch.linalg.LinAlgError("the algorithm failed to converge")


@pytest.mark.parametrize("n, d", [(300, 64), (60, 200)])     # the primal and the dual form
def test_ridge_fallback_gives_the_same_head(monkeypatch, n, d):
    args = problem(n, d, live=20)
    W, b, lam, acc, per = ridge_fit(*args)

    monkeypatch.setattr(torch.linalg, "eigh", no_convergence)
    W2, b2, lam2, acc2, per2 = ridge_fit(*args)
    assert (lam2, acc2, per2) == (lam, acc, per)
    assert torch.allclose(W2, W, atol=1e-9) and torch.allclose(b2, b, atol=1e-9)


def test_ridge_fallback_does_not_hide_a_broken_network(monkeypatch):
    X, *rest = problem(300, 64, live=20)
    X[0, 0] = float("nan")
    monkeypatch.setattr(torch.linalg, "eigh", no_convergence)
    with pytest.raises(torch.linalg.LinAlgError):
        ridge_fit(X, *rest)
