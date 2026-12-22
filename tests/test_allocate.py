import numpy as np

from hardfreeze import allocate


def test_budget_takes_top_free_units_only():
    scores = {"a": np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0.0])}
    free = {"a": np.array([0, 1, 1, 1, 0, 1, 1, 1, 1, 1], bool)}
    keep, short = allocate.budget(scores, free, {"a": 10}, rho=0.3)
    assert keep["a"].sum() == 3 and not short
    assert set(np.flatnonzero(keep["a"])) == {1, 2, 3}
    assert not (keep["a"] & ~free["a"]).any()


def test_budget_reports_shortfall_and_layers_filter():
    scores = {"a": np.arange(4.0), "b": np.arange(4.0)}
    free = {"a": np.array([1, 0, 0, 0], bool), "b": np.ones(4, bool)}
    keep, short = allocate.budget(scores, free, {"a": 4, "b": 4}, rho=0.5, layers=["a"])
    assert keep["a"].sum() == 1 and short == {"a": 1}
    assert keep["b"].all()                                  # not pruned: keeps all free units


def test_asfs_grid_respects_budget_and_picks_best():
    rng = np.random.default_rng(0)
    scores = {"a": rng.random(10), "b": rng.random(20)}
    free = {"a": np.ones(10, bool), "b": np.ones(20, bool)}

    def new_params(keep):
        return int(keep["a"].sum() * 10 + keep["b"].sum() * 5)

    def evaluate(keep):                                     # accuracy grows with kept units
        return float(keep["a"].sum() + keep["b"].sum())

    keep, taus, table = allocate.asfs_grid(scores, free, {"a": 10, "b": 20}, 0.5, evaluate, new_params,
                                           grid=[0.1, 0.3, 0.5, 0.7, 0.9], tol=0.0)
    assert len(table) == 25
    assert new_params(keep) <= new_params(allocate.budget(scores, free, {"a": 10, "b": 20}, 0.5)[0])
    feasible = [r for r in table if r["feasible"]]
    assert evaluate(keep) == max(r["val_acc"] for r in feasible)
