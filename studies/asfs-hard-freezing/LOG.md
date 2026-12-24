<!-- Lab log for study `asfs-hard-freezing`. Newest entry first.
     Add an entry with `record.py log asfs-hard-freezing`; the format is in standards/RECORDS.md. -->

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
