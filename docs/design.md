# Design of the hard-freezing harness (`hardfreeze/`)

This page explains how our continual-learning harness works and why it is built this way. It is written for the team and our supervisors. The code is in [`hardfreeze/`](../hardfreeze/), and every rule below is checked by a test in [`tests/`](../tests/).

## What the harness does

One network learns a sequence of tasks in *task-incremental learning* (TIL): every task has its own classes and its own output layer (its *head*), and at test time we are told which task an image belongs to. The network's hidden *units* are its convolutional filters and hidden fully connected (FC) neurons. Every unit has an owner, which is either "free" or the task that kept it.

For each task *t*, in order:

1. **Re-initialise and add a head.** Free units are re-initialised, and the network gets a new head for task *t*.
2. **Train.** The free units and head *t* train on task *t*. Units kept by earlier tasks take part in the forward pass, so the new task can reuse them, but they do not change.
3. **Score.** A *scorer* ranks the free units. The Principal Gradient Importance (PGI) of Artificial Structure Function Search (ASF-S) is one scorer; weight magnitude (L1), Taylor importance and random choice are others.
4. **Select and freeze.** The best free units go to task *t* and are frozen. The others are released for the next task.
5. **Recover.** Task *t*'s accuracy is recovered after the selection. The *recovery tier* says what may be retrained (see below).
6. **Check.** Every finished task is evaluated again. Its outputs must be bit-for-bit what they were when the task finished.

At inference, the task id selects the units that tasks 1 to *t* own, plus head *t*. `checkpoint.load_task_model(path, t)` cuts out exactly that network as a smaller standalone model.

## Five findings that shaped the design

1. **PGI is undefined for 2-class tasks.** PGI is computed from the head's *functional connectivity*, a graph with one node per output unit. For a 2-unit head, the diffusion operator always has the same second eigenvector, [1, −1]/√2. So every first principal gradient (PG1) is identical, the correct-minus-incorrect contrast is zero, and the principal component analysis (PCA) returns NaN; we checked this with the W1 code. Our primary benchmarks therefore use at least 5 classes per task. The harness raises `PGIUndefined` instead of silently returning numbers. With 5 classes, the contrast has rank at most 4, so ASF-S's "top 4 components" keep 100% of the variance and that step has no effect.
2. **Conv2Net's head dominates its parameters.** Conv2Net's head reads 16,384 features, which is 82K parameters per 5-class task, against about 19K in both convolutions together. Retraining only the head is then a strong linear probe, whatever units were kept, which would hide the effect we want to measure. Conv2Net is for development and regression anchors only; Conv6Net is the main CIFAR backbone, and LeNet-300-100 the MNIST one.
3. **Freezing must survive the optimiser.** `torch.optim.Adam(weight_decay=λ)` adds λ·w to the gradient inside `step()`, so a weight whose gradient was zeroed still moves. `protect.HardFreeze` therefore zeroes the frozen gradients *and* copies the frozen values back after every step. The test `test_gradient_masking_alone_leaks_under_adam_weight_decay` shows the leak and that weight decay causes it.
4. **A zeroed filter is not silent.** A filter with zero weights still outputs ReLU(β − γμ/σ) after batch normalisation (BN). Units are therefore switched off by a *gate* on their output (after BN and ReLU), never by zeroing their weights (`test_gate_silences_a_unit_but_zero_weights_do_not`).
5. **With batch normalisation, the size of a filter's weights is arbitrary.** Doubling a filter's weights doubles its running standard deviation σ, and BN divides by σ, so the network computes exactly the same function. Until 2026-12-26 our PGI multiplied each unit's path to the output by γ/σ, so this meaningless rescaling halved the filter's score. The score now uses γ alone for the layer being scored (`test_pgi_aligned_ignores_a_filter_rescaling_that_keeps_the_function`). The factor γ/σ stays where importance is passed back to earlier layers, because there it multiplies the filter's own weights and the two scales cancel. LeNet has no BN, so its results did not change.

## The freezing rules ("strict" semantics)

A frozen unit computes a fixed function of the input, forever:

- Its incoming weights, bias, BN scale and shift, and BN running statistics never change. `OwnedBatchNorm2d` normalises frozen channels with their stored statistics even while later tasks train.
- It reads only units owned by its own task or earlier tasks. Weights from units that are still free, or that later tasks own, are set to zero when the unit is frozen (`ownership.zero_back_edges`), and `ownership.check_strict` verifies this after every task.
- Head *t* reads only units owned by tasks 1 to *t*.

As a consequence, backward transfer (how later tasks change earlier ones) is exactly zero by construction. We report it as a check of the code, not as a result. Ownership is stored as one small integer per unit, and task masks are nested (task *t* uses owners 1 to *t*), so the masks of every task take a few hundred bytes. The proposal's Huffman compression of masks is not needed at unit level.

## Choices and their defaults

| Choice | Default | Other options |
|---|---|---|
| Scorer (`scorer`) | `pgi_aligned` | PGI variants: `pgi_randdir`, `pgi_literal`, `pgi_cos`, `pgi_aligned_w1` (see [below](#the-pgi-variants)). Others: `l1`, `l2`, `taylor`, `act_mean`, `bn_gamma`, `random` |
| How many units a task keeps (`alloc.mode`) | `budget`: ρ·N per layer, ρ = 1/T, top-scoring free units | `counts` (fixed numbers, for anchors), `asfs_grid` (ASF-S per-layer thresholds chosen by validation accuracy of a closed-form head, within a parameter budget) |
| Recovery tier (`recovery.tier`) | `R1`: only head *t* retrains, every BN in eval mode | `R0` none, `R1_ridge` closed-form head, `R2` BN statistics of the new units re-estimated then R1, `R3` new units and head retrain |
| Released units (`reinit`) | re-initialised at the next task | `false` keeps their trained values |
| PG1 samples (`pgi`) | task's validation split; up to 50 per class and correct/incorrect group; a class counts only with ≥ `S_min` (10) in both groups; at least 3 such classes | MNIST configs use `S_min: 5` because a trained LeNet makes few errors |

**Departures from the paper, all deliberate:**

- **Conv6Net's head.** For Conv6Net the per-task head is the output layer `fc2` only. `fc1` (256 neurons) is a shared, prunable unit layer, because a per-task `fc1` would add 524K parameters per task (Conv6Net has 815K). The paper's "FC fine-tune" retrains both FC layers.
- **The mean head weight w̄.** For PGI, the mean output-layer weight w̄ is the mean of head *t*'s weights.
- **"Aligned" PGI.** The paper's Eq. 12 multiplies vectors of different lengths, so it cannot be computed as written. We use a dimensionally consistent reading, "aligned" PGI, which started in our W1 reproduction. **It is our variant, not the paper's method**, and reports should call it "aligned PGI". The authors' own procedure is available as `pgi_literal`; on Conv2Net in W1, their formula behaved like random selection.

## The PGI variants

All of them need a task head with at least 3 classes, and raise `PGIUndefined` otherwise.

| Scorer | What it computes | Use it to |
|---|---|---|
| `pgi_aligned` | Our PGI: the unit's effective weight to each output, projected on the PG1 contrast directions | test our method |
| `pgi_randdir` | The same, with the PG1 directions replaced by random orthonormal ones (one seeded draw per task) | measure what PG1 contributes: it is the only difference from `pgi_aligned` |
| `pgi_cos` | The cosine version of `pgi_aligned`, which ignores the unit's size | measure what is left of PGI without weight size |
| `pgi_literal` | The authors' scripts: PG1 from one image per class, Eq. 12 cut to the first few entries of each vector | test the paper's method as it was run |
| `pgi_aligned_w1` | `pgi_aligned` with the old γ/σ factor | compare with W1 numbers only |

- **`pgi_literal` reads very few weights.** It uses as many incoming weights per unit as the task has classes: 5 weights for a 5-class task. For LeNet's `fc1` on MNIST, these belong to background pixels. We made two changes to the authors' procedure: the image choice is seeded, and a tiny negative eigenvalue is treated as zero instead of giving NaN.
- **`pgi_aligned_w1` equals the W1 code** on dense Conv2Net with one head (`test_pgi_aligned_w1_matches_w1_on_dense_conv2net`).
- **Not fixed: units without BN** (LeNet; Conv6Net's `fc1`). Multiplying such a unit's incoming weights by c and dividing its outgoing weights by c also leaves the network unchanged, and it changes both our PGI and L1. Removing this would need a measure of how strongly each unit activates.

## Running it

```bash
pip install -r requirements.txt                       # on the GPU server: install the CUDA build of torch first
python -m pytest tests -q                             # 46 tests, CPU, under a minute
python scripts/run_sequence.py --config configs/smoke_synthetic.yaml --out outputs/smoke   # seconds, no download
# a recorded run (writes to $NP_OUTPUTS/<repo>/<study>/<run-id>/):
uv run tools/record.py run asfs-hard-freezing --tag c100-pgi-r1 --seed 42 -- \
    python scripts/run_sequence.py --config configs/split_cifar100_conv6net.yaml
# any setting can be overridden:
python scripts/run_sequence.py --config configs/split_cifar100_conv6net.yaml --set scorer=l1 --set recovery.tier=R3
python scripts/aggregate.py outputs/... --by scorer tier --metric acc_test --paired-ref scorer=l1
```

For GPU runs that will be compared by seed, add `--set deterministic=true`. A seed alone does not fix the result on a GPU, because the fastest kernels round differently from run to run. With this option, runs with the same seed on the same GPU model should train the same network, so that all scorers select from it. Check that `dense` in `run_summary.json` is equal across the scorers of a seed. The option is off by default.

`notebooks/kaggle_conv2net_cifar10.ipynb` runs the CIFAR-10 regression anchor and a scorer comparison on Kaggle.

The data root is `data_root` in the config, else `$HF_DATA`, else `./data`. Each run writes:

- `config.json`
- `tasks.jsonl`: one record per task, with accuracies before and after selection, kept units, recovery cost, PGI diagnostics and capacity
- `acc_val.csv`: the T × T validation accuracy matrix
- `acc_test.csv`: one final look at each task's test split, logged in `test_access.jsonl`
- `capacity.csv`
- `selection/taskN.npz`: the scores and kept masks
- `run_summary.json`
- `checkpoint.pt`

## Metrics

- **ACC** is the mean final accuracy over tasks.
- **BWT** is asserted to be 0.
- **FWT** compares A[j, j] with the same pipeline run on task *j* alone (`--set only_tasks=[j]`).
- **Capacity** is reported in units and in parameters actually owned under the strict rule. Edges that the rule forbids are counted as unused.
- **Retraining overhead** is reported as recovery epochs, samples and wall-clock time.
- **Selection overhead** is the scoring time and the grid-search time.
- **Task-model size** is the backbone parameters, head parameters and FLOPs of each task's compact model.

## Not built yet

- **Task-specific BN (`bn: task_specific`).** This ablation, needed for a like-for-like PackNet comparison, is planned but not implemented.
- **PackNet baseline (milestone M3).** Weight-level magnitude pruning with prune-and-retrain, and the optional Avalanche cross-check in a separate environment.
- **MNIST regression anchor.** The config exists (`configs/anchor_mnist_lenet_fc1.yaml`), but the run has not been done. The CIFAR-10 anchor ran on 2026-12-27: R3 agreed with cifar10-repro, and R1 fell 0.64 points outside its accepted range, with no bug found (see the study log).
