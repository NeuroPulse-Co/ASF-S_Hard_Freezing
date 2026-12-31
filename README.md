# ASF-S Hard Freezing

Continual learning with hard freezing. A single network learns a sequence of tasks, one after another. After each task, we keep the units that matter most for it, freeze them so that later tasks cannot overwrite them, and free the rest for the next task. Which units count as "most important" is the research question: we compare the Principal Gradient Importance (PGI) score from Artificial Structure Function Search (ASF-S), which ranks units by how they shape the output layer's Artificial Functional Connectivity (AFC), with simple scores such as weight magnitude. PackNet, the best-known method of this kind, uses weight magnitude.

Part of **NeuroPulse**, a final-year research project on structure-function-aware pruning for continual learning. Project site: https://neuropulse-co.github.io · Organisation: https://github.com/NeuroPulse-Co

**Workstream:** W3, Continual learning: hard freezing. It builds on the filter scorers in [AFC-Prune](https://github.com/NeuroPulse-Co/AFC-Prune) (W2), and on what we learned in [ASF-S](https://github.com/NeuroPulse-Co/ASF-S) (W1).

## Where this stands

The harness is built and tested (`hardfreeze/`, 49 tests on CPU); its design is in [docs/design.md](docs/design.md). The first GPU runs are done: single-task CIFAR-10 with Conv2Net, and a Split-CIFAR-10 pilot with Conv6Net, 4 scorers with 3 kinds of recovery, repeated with 10% of the units per task instead of 30% (results in the [study log](studies/asfs-hard-freezing/LOG.md)). The main benchmark, Split-CIFAR-100, has not been run. The studies, in order:

1. **Hard freezing with a pluggable scorer** ([`asfs-hard-freezing`](studies/asfs-hard-freezing/)): PGI, L1, Taylor and random, at equal capacity per task, with head-only recovery against retraining, over 5 seeds. It starts with two single-task regression anchors that must reproduce our W1 results.
2. **PackNet in the same harness**, as the fixed-ratio, weight-level baseline.

**Benchmarks.** We use at least 5 classes per task: Split-MNIST 2×5, Split-CIFAR-10 2×5 and Split-CIFAR-100 10×10 (the main one, on Conv6Net). The common 5-tasks-of-2-classes splits are only a supplementary condition, without PGI. With a 2-unit task head, PGI is undefined: every first principal gradient is [1, −1]/√2, so the correct-minus-incorrect contrast is exactly zero (see docs/design.md).

Our pruning results so far shape what we expect. In single-task pruning, corrected PGI beats random choice but loses to simple scores (see AFC-Prune S1). So the main question here is whether functional connectivity helps *continual* learning in ways that single-task pruning does not show. We will report the answer either way.

We measure each method by four things:
- average accuracy over all tasks
- how much of the network each task uses
- how much retraining each task needs
- forward transfer, meaning how much earlier tasks help with later ones

Backward transfer measures forgetting. We report it too, but it is zero by construction when units are frozen.

## Studies

| Study | Question | Status | Owner |
|---|---|---|---|
| [`asfs-hard-freezing`](studies/asfs-hard-freezing/) | Does PGI-guided hard freezing preserve accuracy across a task sequence with head-only recovery, compared with keeping the largest-weight units? | running (success criterion confirmed; Split-CIFAR-100 not run yet) | Ravindu Wanigasooriya |

## Layout

| Path | What it is |
|---|---|
| `hardfreeze/` | The harness: maskable models, ownership and freezing, the ASF-S maths (`asfs/`), scorers (`scores/`), allocation, recovery tiers, the per-task loop |
| `configs/` | Run configurations: smoke runs, regression anchors, primary and supplementary benchmarks |
| `scripts/` | `run_sequence.py` (one task sequence) and `aggregate.py` (seeds → mean, 95% confidence interval, paired differences) |
| `notebooks/` | Runs on Kaggle's free GPUs, with instructions inside. `kaggle_conv2net_cifar10.ipynb`: the Conv2Net pipeline check and a scorer comparison on single-task CIFAR-10. `kaggle_conv6net_split_cifar10_pilot.ipynb`: the Conv6Net pilot on Split-CIFAR-10. `kaggle_conv6net_split_cifar10_10pct.ipynb`: the same test with 10% of the units kept per task instead of 30% |
| `tests/` | Invariant tests: frozen units unchanged, backward transfer 0, compact task models equal the full network, PGI unaffected by filter rescaling, its old formula equal to our W1 code |
| `docs/design.md` | How the harness works and why |

## How to run

```bash
pip install -r requirements.txt                                                 # CUDA torch first on the GPU server
python -m pytest tests -q                                                       # CPU, under a minute
python scripts/run_sequence.py --config configs/smoke_synthetic.yaml --out outputs/smoke
uv run tools/record.py run asfs-hard-freezing --tag <tag> --seed 42 -- \
    python scripts/run_sequence.py --config configs/split_cifar100_conv6net.yaml --set scorer=l1
uv run tools/record.py new <study-id> --workstream W3 --owner "Your Name"      # start another study
```

## How we keep records

We follow the [NeuroPulse record standard](https://github.com/NeuroPulse-Co/.github/blob/main/standards/RECORDS.md). Each study in `studies/<id>/` has a `study.yaml`, a `LOG.md` and one `runs/<run-id>/run.yaml` per run, and `showcase/` holds the curated pages that the project website publishes. Write the success criterion in `study.yaml` **before** the first run, so that it counts as pre-registered. `uv run tools/record.py check` validates everything, and it also runs in CI.
