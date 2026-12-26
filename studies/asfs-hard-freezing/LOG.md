<!-- Lab log for study `asfs-hard-freezing`. Newest entry first.
     Add an entry with `record.py log asfs-hard-freezing`; the format is in standards/RECORDS.md. -->

# 2026-12-26 — PG1 adds nothing measurable after recovery on Split-MNIST, and the PGI score no longer depends on filter scale
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: LAPTOP-UJ84M16G · Commit: 6e35d49 (with uncommitted changes) · Runs: 20261226-1130-LAPTOP-UJ84M16G-smnist-r03-* and 20261226-1142-LAPTOP-UJ84M16G-smnist-r03-1t-* (12 runs)

## Run
Code changes (carried out with Claude Code; 45 tests pass, up from 31):
- **`pgi_aligned` fixed.** The score of a layer with batch normalisation now uses γ instead of γ/σ. Before, multiplying
  a filter's weights by a constant changed its score although the network computed the same thing. LeNet has no batch
  normalisation, so every result of 2026-12-22 stays valid. The old formula is kept as `pgi_aligned_w1`, and the
  CIFAR-10 anchor config uses it, because that anchor is compared with cifar10-repro.
- **`pgi_randdir` added.** It is `pgi_aligned` with the first principal gradient (PG1) directions replaced by random
  ones. The difference between the two is what PG1 contributes.
- **`pgi_literal` added.** It is the ASF-S authors' own procedure: PG1 from one image, and only the first few weights of
  each unit. Its two parts agree with the authors' functions to 4e-10 or better.

The runs repeat the setup of 2026-12-22 (Split-MNIST, LeNet-300-100, 30% of every layer kept per task, recovery tier R1).
They are exploratory, not the pre-registered benchmark.

| What | Command or run id | Result |
|---|---|---|
| `pgi_randdir`, `pgi_literal` × seeds 42, 43, 44 | `python scripts/run_sequence.py --config configs/split_mnist_lenet.yaml --set scorer=<s> --set alloc.rho=0.3`, through `record.py run` | 6 runs, exit code 0, 8 to 9 minutes each |
| `pgi_aligned`, `l1` × the same seeds, repeated | the same, tag `smnist-r03-1t-*` | 6 runs, exit code 0, 7 to 8 minutes each |
| Paired summaries | `python scripts/aggregate.py <runs> --by scorer --metric acc_test --paired-ref scorer=<l1, pgi_aligned>` | [against L1](results/20261226-split-mnist-r03-acc-test-vs-l1.csv), [against PGI](results/20261226-split-mnist-r03-acc-test-vs-pgi.csv) |

**Why PGI and L1 were repeated.** Today's runs used one CPU thread and the runs of 2026-12-22 did not. This changes
rounding, so the same seed trains a slightly different network (task 1, seed 42: 99.08% against 99.20% on validation).
The 12 runs below share one setting, and for each seed all four scorers select from the identical task 1 network.

Final average accuracy over both tasks (test split, mean ± standard deviation over 3 seeds), with paired differences and
their 95% confidence intervals. The last two columns are means over the seeds.

| Scorer | Final accuracy (test) | Difference from PGI | Difference from L1 | Right after selection, task 1 / task 2 (validation) | Recovery epochs, task 1 / task 2 |
|---|---|---|---|---|---|
| L1 magnitude (`l1`) | 98.94 ± 0.09 | +0.16 [+0.03, +0.29] | reference | 98.68 / 98.22 | 25 / 21 |
| PGI (`pgi_aligned`) | 98.78 ± 0.10 | reference | −0.16 [−0.29, −0.03] | 98.02 / 96.89 | 26 / 25 |
| PGI with random directions (`pgi_randdir`) | 98.78 ± 0.16 | −0.00 [−0.17, +0.16] | −0.16 [−0.38, +0.05] | 96.37 / 93.90 | 40 / 42 |
| Authors' procedure (`pgi_literal`) | 98.14 ± 0.41 | −0.64 [−1.79, +0.52] | −0.80 [−2.01, +0.42] | 92.06 / 94.03 | 47 / 58 |

Because one random draw is noisy, we also scored 100 random draws per seed on the same task 1 networks (validation accuracy
right after selection, 30% of units kept; no recovery; the script is not in the repository). For real PG1, this check gives
exactly the accuracy recorded in the runs.

| Seed | PGI with real PG1 | PGI with random directions: median (range of 100 draws) | Draws that real PG1 beats | Output-weight size alone, no directions | L1 |
|---|---|---|---|---|---|
| 42 | 99.00 | 98.89 (92.04 to 99.12) | 89% | 99.00 | 99.00 |
| 43 | 98.61 | 98.27 (79.75 to 99.26) | 65% | 99.28 | 99.20 |
| 44 | 96.45 | 94.60 (87.14 to 97.48) | 83% | 97.35 | 97.83 |

## Findings
- **After recovery, PG1 makes no measurable difference.** Replacing its directions with random ones changes final accuracy
  by −0.00 points, with a 95% confidence interval of −0.17 to +0.16.
- **Before recovery, real PG1 may help a little over random directions.** It was ahead on both tasks in all three seeds,
  it beat the median random draw in every seed, and recovery took fewer epochs on average. Three seeds are too few to be sure.
- **But PG1 does not beat plain weight size.** On task 1, ranking units by the size of their output weights, with no
  directions at all, was as good as PGI in one seed and better in the other two. L1 gave the same picture.
- **PGI and its random version mostly keep the same units:** 73 to 85 of 90 in `fc1` and 12 to 20 of 30 in `fc2` on
  task 1. Chance would give 27 and 9. The weight-size part of the score decides most of the selection.
- **L1 is now slightly but consistently ahead of PGI:** +0.16 points, with a confidence interval that excludes 0. On
  2026-12-22 the difference was +0.10 and the interval included 0.
- **The authors' procedure had the lowest mean of the four, but was not clearly worse than PGI.** Its interval is wide.
- Backward transfer was exactly 0 in all 12 runs. This checks the freezing code; it is not a result.
- Limits: MNIST is easy, so recovery hides most differences. There are only 3 seeds and 5 classes per task, where up to 4
  directions cover nearly the whole 5-dimensional output space, which leaves PG1 little room to matter. The fixed
  batch-normalisation factor is not exercised here, because LeNet has none.

## Next
- [ ] Add `pgi_randdir` to the Split-CIFAR runs with Conv6Net. With 10 classes per task, 4 directions no longer cover the
      output space, so PG1 has a fairer chance to matter there.
- [ ] Consider an "output-weight size" scorer as a baseline: it is PGI without PG1.
- [ ] Use one thread setting for all runs that are compared by seed.
- [ ] Commit the code before the next recorded runs, so that `run.yaml` points to a clean commit.

# 2026-12-22 — On Split-MNIST, PGI ties L1 magnitude, and PGI with the magnitude removed is no better than random
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: LAPTOP-UJ84M16G · Commit: ed72055 · Runs: 20261222-1022-LAPTOP-UJ84M16G-smnist-r03-* to 20261222-1038-LAPTOP-UJ84M16G-smnist-r03-* (12 runs)

## Run
These are the first runs of the harness on real data. They are exploratory: Split-MNIST (two tasks of five digits)
on LeNet-300-100, run on a laptop CPU, not the pre-registered Split-CIFAR-100 benchmark. Each task keeps 30% of
every unit layer (`alloc.rho=0.3`, so the second task is pruned too; with the default of one half, the last task
keeps every remaining unit and its scorer is never tested). Recovery is tier R1: only the task's output layer
retrains. The runs were started without `record.py`, so their `run.yaml` files are backfilled.

| What | Command or run id | Result |
|---|---|---|
| 4 scorers × 3 seeds (42, 43, 44) | `python scripts/run_sequence.py --config configs/split_mnist_lenet.yaml --set scorer=<pgi_aligned, pgi_cos, l1, random> --set seed=<s> --set alloc.rho=0.3` | all 12 finished, exit code 0, 5 to 8 minutes each |
| Paired summary against L1 | `PYTHONIOENCODING=utf-8 python scripts/aggregate.py <outputs> --by scorer --metric acc_test --paired-ref scorer=l1` | [results/20261222-split-mnist-r03-acc-test.csv](results/20261222-split-mnist-r03-acc-test.csv) |

Final average accuracy over both tasks (test split, mean ± standard deviation over 3 seeds), and the paired
difference from L1 on the same seeds with its 95% confidence interval:

| Scorer | Final accuracy (test) | Paired difference from L1 | Task 1 right after selection (validation) | Task 2 right after selection (validation) | Recovery epochs, task 1 / task 2 |
|---|---|---|---|---|---|
| L1 magnitude (`l1`) | 98.96 ± 0.02 | reference | 99.01 | 98.24 | 18 / 12 |
| PGI, aligned (`pgi_aligned`) | 98.86 ± 0.08 | −0.10 [−0.27, +0.06] | 98.94 | 98.07 | 20 / 24 |
| PGI without magnitude (`pgi_cos`) | 95.13 ± 1.46 | −3.83 [−7.46, −0.21] | 64.85 | 74.00 | 100 / 85 |
| Random (`random`) | 96.62 ± 0.73 | −2.34 [−4.22, −0.47] | 65.18 | 86.62 | 88 / 59 |

## Findings
- Backward transfer was exactly 0 in all 12 runs, with no drift in the logits of finished tasks. This checks the
  freezing code; it is not a result.
- Principal Gradient Importance (PGI) and L1 magnitude cannot be told apart here: the paired difference is −0.10
  points and its 95% confidence interval includes 0. They also keep nearly the same units. On task 1, PGI and L1
  share 73 to 81 of the 90 units each keeps in `fc1`, and their rankings have a Spearman correlation of 0.91 to 0.94
  (0.69 to 0.86 in `fc2`).
- The magnitude-free variant, the cosine between a unit's effective output vector and the PGI directions, carries
  no useful selection signal on this task. Right after selection it leaves task 1 at 64.9% on validation, the same
  as random selection (65.2%), while PGI and L1 stay near 99%. Its ranking is uncorrelated with L1 (Spearman −0.00
  to 0.06 in `fc1`), and its overlap with L1 (26 to 34 of 90 units) is what random choice gives (about 27).
- So on Split-MNIST the useful part of PGI is its weight-size factor. This answers the open question from the ASF-S
  repository's `mnist-lenet-sanity` study, at least for this network and dataset, and matches this study's hypothesis
  that PGI would not beat L1.
- Limits: MNIST is easy enough that PGI and L1 both stay near 99%, so small differences between them cannot show.
  Three seeds give wide intervals, and the difference between `pgi_cos` and random is within noise. Recovery of
  `pgi_cos` on task 1 stopped at the 100-epoch cap in every seed, so its recovered accuracy may be slightly low.
- `scripts/aggregate.py` crashes on a Windows console (cp1252) when it prints "Δ"; setting `PYTHONIOENCODING=utf-8`
  works around it.

## Next
- [ ] Run the same four scorers on Split-CIFAR-10 with Conv6Net on a GPU, with recovery tiers R1 and R3. That is
      where the magnitude-free signal would have to show its value, if it has any.
- [ ] Bring these results and the ASF-S reproduction findings to the supervisors, together with the reframed
      contributions in the ASF-S repository's `plan.md`.
- [ ] Confirm the draft success criterion in `study.yaml` before the first GPU run, and set the status to running.
- [x] Fix the encoding crash in `scripts/aggregate.py` (done 2026-12-24: it now switches its console output to
      UTF-8, so `PYTHONIOENCODING` is no longer needed).
