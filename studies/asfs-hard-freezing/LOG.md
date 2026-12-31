<!-- Lab log for study `asfs-hard-freezing`. Newest entry first.
     Add an entry with `record.py log asfs-hard-freezing`; the format is in standards/RECORDS.md. -->

# 2026-12-31 — With 10% of the units kept, it is undecided whether the choice of units matters: with R3, random choice is about 1 point behind L1, and the interval includes 0
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: kaggle (2 × Tesla T4) · Commit: 2274486 · Runs: 20261230-*-kaggle-sc10-conv6net-r01-* (40 runs)

## Run
The pilot kept 30% of the units per task. With R3, the choice of units then hardly mattered. This test asks whether that
changes with 10% per task, the share planned for Split-CIFAR-100. The share is the only setting that differs from the pilot:
Split-CIFAR-10 (2 tasks of 5 classes), Conv6Net, seeds 42 to 46. The runs are exploratory. The success criterion in
`study.yaml` is about Split-CIFAR-100.

| What | Command or run id | Result |
|---|---|---|
| 4 scorers × `R1_ridge` and `R3` × seeds 42 to 46 | `python scripts/run_sequence.py --config configs/split_cifar10_conv6net.yaml --set scorer=<s> --set recovery.tier=<t> --set alloc.rho=0.1 --set val_fraction=0.2 --set recovery.patience=30 --set calib_samples=20000 --set deterministic=true`, started with `notebooks/kaggle_conv6net_split_cifar10_10pct.ipynb` | 40 runs, exit code 0, 9 hours 52 minutes on 2 GPUs |
| Paired summaries | `python scripts/aggregate.py <runs> --by scorer tier --metric acc_test --paired-ref <scorer=l1, scorer=pgi_aligned, scorer=random, tier=R1_ridge>` | [against L1](results/20261230-sc10-conv6net-r01-acc-test-vs-l1.csv), [against PGI](results/20261230-sc10-conv6net-r01-acc-test-vs-pgi.csv), [against random](results/20261230-sc10-conv6net-r01-acc-test-vs-random.csv), [against R1_ridge](results/20261230-sc10-conv6net-r01-acc-test-vs-r1-ridge.csv) |
| Accuracy during R3 retraining | `recovery_curve.csv` in each run folder | [best validation accuracy so far, by number of passes](results/20261230-sc10-conv6net-r01-r3-recovery-curves.csv) |

For each seed, all 8 setups started from the same trained network, and it was the pilot's network.

**The rule, fixed before the runs** (written in the notebook at commit 2274486). It uses L1 minus random choice with R3, in
average test accuracy. If the 95% interval is entirely above 1 point, the choice of units matters. If it is entirely below 1
point, it hardly matters. Anything else is undecided and needs more seeds.

**Result: undecided.** The difference is +1.15 points, with an interval of [−0.35, +2.66].

Test accuracy after both tasks (mean over 5 seeds ± standard deviation). Chance is 20%.

| Scorer | R1_ridge | R3 | R3, task 1 | R3, task 2 |
|---|---|---|---|---|
| L1 magnitude (`l1`) | 50.03 ± 2.94 | 76.88 ± 0.58 | 68.75 | 85.00 |
| PGI (`pgi_aligned`) | 48.81 ± 4.19 | 76.87 ± 0.49 | 68.95 | 84.78 |
| PGI with random directions (`pgi_randdir`) | 49.77 ± 1.68 | 76.50 ± 0.66 | 68.72 | 84.28 |
| Random (`random`) | 48.26 ± 3.93 | 75.72 ± 0.70 | 67.26 | 84.18 |

Paired differences in average test accuracy, with 95% confidence intervals. The 30% columns are the pilot (2026-12-30):

| Difference | R1_ridge, 10% | R1_ridge, 30% | R3, 10% | R3, 30% |
|---|---|---|---|---|
| L1 − random | +1.77 [−3.17, +6.71] | +4.81 [+1.52, +8.10] | **+1.15 [−0.35, +2.66]** | +0.56 [+0.18, +0.94] |
| PGI − random | +0.55 [−1.59, +2.68] | +3.48 [+0.51, +6.45] | +1.15 [−0.07, +2.36] | +0.33 [+0.05, +0.61] |
| PGI − L1 | −1.23 [−6.40, +3.95] | −1.32 [−3.02, +0.37] | −0.01 [−0.86, +0.85] | −0.23 [−0.58, +0.12] |
| PGI − PGI with random directions | −0.97 [−7.66, +5.73] | −0.40 [−2.33, +1.54] | +0.37 [−0.07, +0.80] | +0.07 [−0.40, +0.54] |

Accuracy during R3 retraining: best validation accuracy so far, mean over both tasks and 5 seeds. This table was not part of
the rule.

| Passes over the data | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| L1 | 58.2 | 65.2 | 68.7 | 71.5 | 75.0 | 77.3 |
| Random | 57.0 | 62.7 | 66.0 | 69.0 | 73.0 | 76.0 |
| L1 − random | +1.14 [−1.11, +3.39] | +2.45 [−0.93, +5.82] | +2.75 [+0.47, +5.02] | +2.49 [+0.78, +4.21] | +1.92 [+0.24, +3.61] | +1.26 [−0.06, +2.58] |

## Findings
- **The main question stays open.** With R3, L1 was ahead of random choice for 4 of 5 seeds, by 1.15 points on average. The
  data fit anything from no advantage to one of 2.7 points.
- **We cannot say that the choice matters more at 10% than at 30%.** The gap to random choice is 0.60 points larger, with an
  interval of [−1.06, +2.26].
- **A good choice seems to be a head start that retraining partly removes.** After 10 to 20 passes, L1 was about 2.5 points
  ahead of random choice, and after 100 passes about 1.3 points (validation). We looked at this after seeing the main
  result, so it is an observation and not a test.
- **PGI and L1 cannot be told apart** with R3: −0.01 points [−0.86, +0.85].
- **PGI's real directions show no certain advantage over random ones** with R3: +0.37 points [−0.07, +0.80]. PGI was ahead for
  4 of 5 seeds.
- **Recovery still matters far more.** R3 is about 27 points better than `R1_ridge` for every scorer. Going from 30% to 10%
  of the units costs 13 to 14 points with R3.
- **`R1_ridge` no longer separates the scorers from random choice.** At 30% it did. At 10% the differences between seeds are
  much larger.
- Backward transfer was exactly 0 in all 40 runs. This checks the freezing code; it is not a result.
- Limits: 2 tasks, one network, 5 seeds. All 40 R3 recoveries stopped at the limit of 100 passes while accuracy was still
  rising (2 to 3 points between pass 50 and 100), so R3 is underestimated here, and the gap might shrink further with longer
  retraining.

## Next
- [ ] Follow the rule and add seeds 47 to 51 with R3, then judge all 10 seeds together and stop there. If the seeds vary as
      much as now, the interval would be about ±0.9 points. That can show whether random choice is behind at all, but it will
      not settle the 1-point limit if the true difference is close to 1 point.
- [ ] Decide with the supervisors whether the main experiment should focus on recovery, since recovery changed accuracy by about
      27 points here and the choice of units by about 1.
- [ ] Decide how long R3 should retrain in the main experiment, because the length changes how much the choice of units matters.

# 2026-12-30 — Conv6Net pilot completed: scoring beats random choice, PGI's real directions do no better than random ones, and the choice of units hardly matters once they are retrained
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: kaggle (2 × Tesla T4) · Commit: 782f153 (25 new runs) and aa05b95 (35 earlier runs) · Runs: 20261228-, 20261229- and 20261230-*-kaggle-sc10-conv6net-r03-* (60 runs)

## Run
This fills the gaps in the pilot of 2026-12-29, so that all 4 scorers are now combined with all 3 kinds of recovery. The
benchmark and settings are the same: Split-CIFAR-10 (2 tasks of 5 classes), Conv6Net, 30% of the units per task. The runs
are exploratory: the success criterion in `study.yaml` is about Split-CIFAR-100.

| What | Command or run id | Result |
|---|---|---|
| 5 new setups × seeds 42 to 46: `pgi_randdir` and `random` with `R1_ridge`; `l1`, `pgi_randdir` and `random` with `R3` | the command of 2026-12-29, started with the updated `notebooks/kaggle_conv6net_split_cifar10_pilot.ipynb` | 25 runs, exit code 0, 6 hours 39 minutes on 2 GPUs |
| Paired summaries of all 60 runs | `python scripts/aggregate.py <runs> --by scorer tier --metric acc_test --paired-ref <scorer=l1, scorer=pgi_aligned, scorer=random, tier=R1, tier=R1_ridge>` | [against L1](results/20261230-sc10-conv6net-r03-acc-test-vs-l1.csv), [against PGI](results/20261230-sc10-conv6net-r03-acc-test-vs-pgi.csv), [against random](results/20261230-sc10-conv6net-r03-acc-test-vs-random.csv), [against R1](results/20261230-sc10-conv6net-r03-acc-test-vs-r1.csv), [against R1_ridge](results/20261230-sc10-conv6net-r03-acc-test-vs-r1-ridge.csv) |

**Can the old and new runs be compared?** Yes. The GPU model, PyTorch version and settings are the same. For each seed, all
12 setups started from the same trained network (the best validation loss before pruning task 1 is identical). The harness
changed in one place between the two commits: `ridge_fit` got a fallback for the case where its eigenvalue routine does not
converge. A small local test had crashed there, with 17 of 256 units active. When the routine converges, the new code gives
exactly the same result as before (10 of 10 test cases). The runs do not record whether the fallback was used.

Test accuracy after the whole sequence (mean over 5 seeds ± standard deviation). Chance is 20%.

| Scorer | R1 | R1_ridge | R3 |
|---|---|---|---|
| L1 magnitude (`l1`) | 42.53 ± 1.58 | 65.29 ± 1.15 | **90.18 ± 0.26** |
| PGI (`pgi_aligned`) | 42.32 ± 4.14 | 63.96 ± 0.42 | 89.95 ± 0.26 |
| PGI with random directions (`pgi_randdir`) | 41.72 ± 2.06 | **64.36 ± 1.39** | **89.88 ± 0.15** |
| Random (`random`) | 39.95 ± 3.06 | **60.48 ± 2.30** | **89.62 ± 0.30** |

The bold values are new. Paired differences in average test accuracy, with 95% confidence intervals:

| Difference | R1 | R1_ridge | R3 |
|---|---|---|---|
| L1 − random | +2.58 [−2.99, +8.15] | +4.81 [+1.52, +8.10] | +0.56 [+0.18, +0.94] |
| PGI − random | +2.37 [−2.00, +6.75] | +3.48 [+0.51, +6.45] | +0.33 [+0.05, +0.61] |
| PGI with random directions − random | +1.77 [−3.33, +6.87] | +3.88 [+0.05, +7.71] | +0.26 [−0.20, +0.71] |
| PGI − L1 | −0.21 [−7.14, +6.73] | −1.32 [−3.02, +0.37] | −0.23 [−0.58, +0.12] |
| PGI − PGI with random directions | +0.60 [−6.35, +7.56] | −0.40 [−2.33, +1.54] | +0.07 [−0.40, +0.54] |

| R3 − R1_ridge, same scorer | Mean and interval |
|---|---|
| L1 | +24.89 [+23.59, +26.20] |
| PGI | +25.99 [+25.25, +26.73] |
| PGI with random directions | +25.52 [+23.89, +27.15] |
| Random | +29.14 [+26.46, +31.82] |

## Findings
- **Scoring beats random choice.** With `R1_ridge`, L1, PGI and PGI with random directions were each ahead of random choice
  for all 5 seeds, by 3.5 to 4.8 points on average. `R1` had been too noisy to show this.
- **PGI's real directions did no better than random ones.** The difference was −0.40 points with `R1_ridge` and +0.07 with
  R3, and both intervals include 0. This fits the view that PGI's gain over random choice comes from how strongly a unit
  affects the outputs, not from the first principal gradient (PG1). It does not prove it: with 5 classes, the 4 directions
  cover almost the whole output space.
- **PGI does not beat L1.** L1 had the higher average with every kind of recovery, but all three intervals include 0. With
  R3 the interval is narrow: on this benchmark, any advantage of PGI over L1 is unlikely to be above about 0.1 points.
- **Once the kept units are retrained, it hardly matters which ones they are.** With R3, the best scorer (L1) is 0.56 points
  ahead of random choice, and all four scorers lie between 89.6% and 90.2%.
- **Retraining only the output layer stays far behind for every scorer,** by 25 to 29 points. The gap is largest for random
  choice.
- Backward transfer was exactly 0 in all 60 runs. This checks the freezing code; it is not a result.
- Limits: one dataset, 2 tasks, one pruning level (30% per task). A smaller share, such as the 10% planned for
  Split-CIFAR-100, may make the choice of units matter more. The intervals are not corrected for the number of
  comparisons, and some only just exclude 0, so they should be read together with the agreement between seeds. 35 of the 40
  R3 recoveries reached the limit of 100 epochs, so R3 may be slightly underestimated. `R1_ridge` chose the smallest λ
  offered (0.001) in 33 of 40 fits, so smaller values may help a little.

## Next
- [ ] Decide, before the first Split-CIFAR-100 run, which recovery the success criterion uses (R1, `R1_ridge` or R3), and
      record the reason. With R3 the scorers differ by about half a point here; with `R1_ridge` they differ more, but
      accuracy is 25 points lower.
- [ ] Discuss with the supervisors whether the research question should move from "which score" to "when does the choice of
      units matter", since recovery changed accuracy far more than the scorer did.
- [ ] Before any Split-CIFAR-100 run, test a 10% share per task cheaply, to see whether the choice of units matters more
      with R3 when fewer units are kept.

# 2026-12-29 — Conv6Net pilot: trained output-layer recovery (R1) fails, hides any difference between scorers, and a direct calculation does 22 points better
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: kaggle (2 × Tesla T4) · Commit: aa05b95 · Runs: *-kaggle-sc10-conv6net-r03-* (35 runs)

## Run
This is the first continual-learning run of the harness on a GPU: Split-CIFAR-10 (2 tasks of 5 classes) with Conv6Net.
Each task keeps 30% of the units in every layer. The runs are exploratory: the success criterion in `study.yaml` is
about Split-CIFAR-100. They were started with `notebooks/kaggle_conv6net_split_cifar10_pilot.ipynb`.

Settings that differ from the config file, and why:
- `alloc.rho=0.3`: with the default of 0.5, the last task would keep every unit that is left.
- `val_fraction=0.2`: PGI needs at least 10 misclassified validation images per class. All 5 classes were usable in
  every PGI run.
- `recovery.patience=30`: in a trial on the paper authors' checkpoint, a pruned Conv6Net stayed near chance for 5 or more
  epochs, so the default of 10 could have stopped runs too early.
- `calib_samples=20000`: `R1_ridge` then uses all training images of the task, like R1.

`R1_ridge` retrains only the output layer, like R1, but calculates it directly with ridge regression.

| What | Command or run id | Result |
|---|---|---|
| 7 setups × seeds 42 to 46 | `python scripts/run_sequence.py --config configs/split_cifar10_conv6net.yaml --set scorer=<s> --set recovery.tier=<t> --set alloc.rho=0.3 --set val_fraction=0.2 --set recovery.patience=30 --set calib_samples=20000 --set deterministic=true` | 35 runs, exit code 0, 7 hours 40 minutes on 2 GPUs |
| Paired summaries | `python scripts/aggregate.py <runs> --by scorer tier --metric acc_test --paired-ref <scorer=l1, scorer=pgi_aligned, tier=R1>` | [against L1](results/20261228-sc10-conv6net-r03-acc-test-vs-l1.csv), [against PGI](results/20261228-sc10-conv6net-r03-acc-test-vs-pgi.csv), [against R1](results/20261228-sc10-conv6net-r03-acc-test-vs-r1.csv) |

Test accuracy after the whole sequence (mean over 5 seeds, ± standard deviation for the average). Chance is 20%. Before
pruning, validation accuracy was 91.9% on task 1 and about 95% on task 2.

| Scorer | Recovery | Average | Task 1 | Task 2 |
|---|---|---|---|---|
| L1 magnitude (`l1`) | R1 | 42.53 ± 1.58 | 35.28 | 49.78 |
| PGI (`pgi_aligned`) | R1 | 42.32 ± 4.14 | 33.33 | 51.32 |
| PGI with random directions (`pgi_randdir`) | R1 | 41.72 ± 2.06 | 31.10 | 52.33 |
| Random (`random`) | R1 | 39.95 ± 3.06 | 34.23 | 45.67 |
| L1 magnitude (`l1`) | R1_ridge | 65.29 ± 1.15 | 56.80 | 73.77 |
| PGI (`pgi_aligned`) | R1_ridge | 63.96 ± 0.42 | 55.42 | 72.51 |
| PGI (`pgi_aligned`) | R3 | 89.95 ± 0.26 | 86.45 | 93.45 |

Paired differences in average test accuracy, with 95% confidence intervals:

| Difference | Mean | Interval | Standard deviation between seeds |
|---|---|---|---|
| PGI − L1, both R1 | −0.21 | [−7.14, +6.73] | 5.59 |
| PGI − PGI with random directions, both R1 | +0.60 | [−6.35, +7.56] | 5.60 |
| PGI − random, both R1 | +2.37 | [−2.00, +6.75] | 3.52 |
| L1 − random, both R1 | +2.58 | [−2.99, +8.15] | 4.49 |
| PGI − L1, both R1_ridge | −1.32 | [−3.02, +0.37] | 1.36 |
| L1: R1_ridge − R1 | +22.76 | [+19.93, +25.58] | 2.27 |
| PGI: R1_ridge − R1 | +21.64 | [+16.38, +26.91] | 4.24 |
| PGI: R3 − R1_ridge | +25.99 | [+25.25, +26.73] | 0.59 |

## Findings
- **R1 does not work here.** It ends at about 42%, and it cannot separate any scorer from random choice.
- **Much of that loss comes from how the output layer is trained, not from the units.** With the same scorer, calculating
  the output layer directly gives about 22 points more.
- **Retraining only the output layer is still far from enough.** With PGI, retraining the task's own units too (R3) is
  26 points better than the direct calculation, and R3 stays within about 6 points of the unpruned network on
  task 1 and 2 points on task 2 (validation).
- **PGI does not beat L1.** With `R1_ridge`, L1 was ahead for 4 of 5 seeds, by 1.32 points on average, but the interval
  includes 0.
- **Whether PG1 matters cannot be judged from these runs.** R1 is too noisy, and with 5 classes the 4 directions cover almost
  the whole output space.
- Backward transfer was exactly 0 in all 35 runs. This checks the freezing code; it is not a result.
- A likely reason for R1's low accuracy is slow training: the learning rate is 1e-4, and in the logs we looked at the
  loss was still falling slowly when recovery ended. We did not test other learning rates here.
- Limits: one dataset, 2 tasks, one pruning level. `random` and `pgi_randdir` were not run with `R1_ridge`, so we do not
  know whether scoring beats random choice there. All R3 recoveries reached the limit of 100 epochs, so R3 may be
  slightly underestimated.

## Next
- [ ] Decide, before the first Split-CIFAR-100 run, which output-layer-only recovery the success criterion uses. It now says
      R1. `R1_ridge` answers the same question with less noise. Record the reason for any change.
- [ ] Decide the number of seeds. With `R1_ridge`, the PGI − L1 difference varied by 1.36 points between seeds. That gives an
      interval of about ±1.7 points with 5 seeds and ±1.0 with 10. The limit in the criterion is 1 point.
- [ ] Discuss with the supervisors what output-layer-only recovery should show at 10% of the units per task, given the
      26-point gap at 30%.
- [ ] Include `pgi_randdir` and `random` with the chosen recovery in the Split-CIFAR-100 runs.

# 2026-12-28 — On single-task CIFAR-10, every scoring rule beats random choice, but PGI's lead over L1 is not certain
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: kaggle (2 × Tesla T4) · Commit: 32b7398 (pipeline check) and 17f65ba (comparison), same harness code · Runs: 20261227-*-kaggle-c10-conv2net-* (14 runs)

## Run
These are the first GPU runs of the harness. They use one task (all ten CIFAR-10 classes) and Conv2Net, and keep 19 of 32
filters in `conv1` and 16 of 64 in `conv2`, the setting of the paper's Table 5. They are exploratory: the success
criterion in `study.yaml` is about Split-CIFAR-100. The runs were started with `notebooks/kaggle_conv2net_cifar10.ipynb`,
with `deterministic=true`. For each seed, all scorers selected from a network with the same validation accuracy.

| What | Command or run id | Result |
|---|---|---|
| Pipeline check: `pgi_aligned_w1` (old formula), seed 42, tiers R1 and R3 | `python scripts/run_sequence.py --config configs/anchor_cifar10_conv2net.yaml --set scorer=pgi_aligned_w1 --set recovery.tier=<R1, R3> --set deterministic=true` | 2 runs, exit code 0; R1 missed its accepted range |
| Comparison: 4 scorers × seeds 42, 43, 44, tier R1 | the same, with `scorer=<l1, pgi_aligned, pgi_randdir, random>` | 12 runs, exit code 0, 19 to 22 minutes each |
| Paired summaries | `python scripts/aggregate.py <runs> --by scorer --metric acc_test --paired-ref scorer=<l1, pgi_aligned, random>` | [against L1](results/20261227-c10-conv2net-acc-test-vs-l1.csv), [against PGI](results/20261227-c10-conv2net-acc-test-vs-pgi.csv), [against random](results/20261227-c10-conv2net-acc-test-vs-random.csv) |

**Pipeline check.** Change in accuracy from the unpruned network, in points. This study measures it on the validation
split; cifar10-repro measured it on the test set, which was also its validation set.

| Recovery | This run | cifar10-repro | Accepted range, set before the run |
|---|---|---|---|
| Everything retrained (R3) | −4.64 | −5.00 (`full`, mean of 3 seeds) | −8 to −2: passed |
| Output layer only, batch normalisation frozen (R1) | −14.64 | −11.13 (`fc_frozen`, 1 run) | −14 to −7: **missed by 0.64** |

The notebook stopped there, as intended. We looked for a bug before continuing:
- The old code (cifar10-repro) and this harness were given the same trained network, the paper authors' Conv2Net
  checkpoint. Given the same directions, they kept the same filters. Validation accuracy was equal after pruning and
  after 30 retraining steps, for R1 and for R3.
- On that network, the old code with frozen batch normalisation lost 14.2 points (one seed, shortened schedule, test
  set). So a drop of this size also occurs with the old code.

We found no bug, so we ran the comparison with the stop switched off. The accepted range was not changed. These checks
ran on a laptop, and their scripts are not in the repository.

**Comparison.** Mean ± standard deviation over 3 seeds, and paired differences with 95% confidence intervals:

| Scorer | Test accuracy | Seeds 42 / 43 / 44 | Difference from L1 | Difference from random | Change on validation |
|---|---|---|---|---|---|
| PGI (`pgi_aligned`) | 63.90 ± 2.20 | 64.77 / 65.53 / 61.39 | +2.07 [−2.69, +6.84] | +5.35 [+2.16, +8.54] | −11.39 ± 1.76 |
| PGI with random directions (`pgi_randdir`) | 62.23 ± 2.64 | 61.13 / 65.24 / 60.31 | +0.40 [−4.21, +5.01] | +3.68 [+0.65, +6.71] | −12.70 ± 2.48 |
| L1 magnitude (`l1`) | 61.82 ± 0.85 | 61.20 / 62.79 / 61.48 | reference | +3.28 [+1.35, +5.20] | −13.23 ± 0.67 |
| Random (`random`) | 58.55 ± 1.45 | 58.15 / 60.15 / 57.34 | −3.28 [−5.20, −1.35] | reference | −16.38 ± 0.86 |

## Findings
- **Choosing filters by any of the three scores beats random choice**, by 3.3 to 5.4 points of test accuracy. All three
  confidence intervals exclude 0.
- **PGI had the highest mean, but these runs cannot show that it beats L1.** It was 3.57 and 2.74 points ahead for
  seeds 42 and 43, and 0.09 behind for seed 44. The interval includes 0.
- **Whether PG1 matters is also open.** Real directions were ahead of random ones for all three seeds, by 3.64, 0.29
  and 1.08 points (mean +1.67, interval −2.68 to +6.02).
- **The result depends strongly on the trained network.** For PGI, final test accuracy ranged from 61.39% to 65.53%
  over three networks. The cifar10-repro result that PGI beats L1 by 1.5 points came from one network, with
  only the fine-tuning seed varied, so its small spread understates the uncertainty.
- **The corrected formula did better than the old one on the one network where both ran** (seed 42, R1): 64.77%
  against 61.16% on test. One seed is not enough to call this an improvement.
- Limits: 3 seeds, one task, one pruning level, head-only recovery only. Four comparisons were made against each
  reference without correcting for multiple comparisons.

## Next
- [x] Run Conv6Net on Split-CIFAR-10 (2 tasks of 5 classes, `alloc.rho=0.3`) as a pilot, including `pgi_randdir`
      (done 2026-12-28).
- [x] Use the pilot to check whether 5 seeds are enough for Split-CIFAR-100. Here the PGI − L1 difference had a standard
      deviation of 1.92 points between seeds. With 5 seeds that gives an interval of about ±2.4 points, too wide for the
      1-point limit in the success criterion. Averaging over 10 tasks may reduce it. Any change to the number of seeds
      must be made in `study.yaml` before the first Split-CIFAR-100 run.
- [ ] Optional: more seeds of this comparison. About 10 would be needed for an interval of ±1.4 points.

# 2026-12-26 — PG1 adds nothing measurable after recovery on Split-MNIST, and the PGI score no longer depends on filter scale
Study: asfs-hard-freezing · Author: Ravindu Wanigasooriya · Host: LAPTOP-UJ84M16G · Commit: 6e35d49 (with uncommitted changes) · Runs: 20261226-1130-LAPTOP-UJ84M16G-smnist-r03-* and 20261226-1142-LAPTOP-UJ84M16G-smnist-r03-1t-* (12 runs)

## Run
Code changes (45 tests pass, up from 31):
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
- [x] Commit the code before the next recorded runs, so that `run.yaml` points to a clean commit (done 2026-12-27).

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
- [x] Confirm the draft success criterion in `study.yaml` before the first GPU run, and set the status to running
      (done 2026-12-27).
- [x] Fix the encoding crash in `scripts/aggregate.py` (done 2026-12-24: it now switches its console output to
      UTF-8, so `PYTHONIOENCODING` is no longer needed).
