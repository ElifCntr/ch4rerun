# Per-epoch record, twelve pretrained runs

1 December 2026. Read only. No model was run and no score file was opened.
Reproduce with `python tools/epoch_traces.py`. Artefacts:

- `reports/epoch_traces.csv`, every epoch of every run at full precision
- `reports/epoch_traces_selection.csv`, the selection table at full precision
- `reports/epoch_traces.log`, every table below as generated
- `figures/epoch_traces.pdf` and `figures/epoch_traces.png`

Before anything was reported the script asserted that every `epochs.csv` row
agrees with its console-log line at the printed precision, that replaying the
selection rule `if ap > best_ap` (`tools/train_arm.py:220`) and the patience
rule over the subset AP column reproduces `best_epoch`, `best_subset_ap`,
`epochs_run` and `stopped_early` in each `summary.json`, that each `best.pt`
stores that epoch and that subset AP, and that the plateau spread reproduces
the `plateau_sd` column of `reports/matrix_results.txt`. All passed.

## A1. Where the per-epoch values live

- **Per-epoch values** are in `runs/<tag>/epochs.csv`, one row per epoch,
  written by `tools/train_arm.py:228` and flushed after each epoch: learning
  rate, training loss, subset AP, subset ceiling, best AP so far, epochs since
  best, `train_s` and `eval_s`. All twelve are committed. The console logs
  `runs/log_<arm>_<seed>.txt` repeat loss and subset AP to four places and
  are committed.
- **Checkpoints on disk: `best.pt` only, in every run.** `tools/train_arm.py:220-224`
  overwrites it whenever subset AP improves, so it holds the selected epoch
  and nothing else. No last-epoch or per-epoch checkpoint exists. The
  checkpoints are not committed, `*.pt` being excluded by `.gitignore`.
- **Per-epoch subset scores were not saved.** The subset evaluation's scores
  are held in memory and discarded after the AP is computed
  (`tools/train_arm.py:212-216`). The only score file a run writes,
  `val_scores.npz`, is the full uncapped pass at the selected checkpoint
  (`tools/train_arm.py:254`).
- **The logged learning rate is the rate for the next epoch.** `sched.step()`
  runs at `tools/train_arm.py:209`, before the row is written at `:228`, so
  the row for epoch 10 records 1e-4 although epoch 10 trained at 1e-3. The
  tables below give both: "lr logged" as written, and "lr in force", the rate
  during the epoch, `base_lr * gamma ** (milestones <= epoch - 1)` from the
  ruled block of `configs/ch4.yaml`. The script asserts that every logged
  value equals the post-step value.

| run | epochs.csv committed | console log committed | checkpoint files on disk | epoch stored in best.pt | best.pt committed | other files beyond epochs.csv, summary.json, val_scores.npz and best.pt |
| --- | --- | --- | --- | --- | --- | --- |
| 2d_single_seed1 | yes | yes | best.pt | 4 | no | none |
| 2d_single_seed2 | yes | yes | best.pt | 1 | no | none |
| 2d_single_seed3 | yes | yes | best.pt | 1 | no | none |
| 2d_tframe_logitavg_seed1 | yes | yes | best.pt | 9 | no | none |
| 2d_tframe_logitavg_seed2 | yes | yes | best.pt | 1 | no | none |
| 2d_tframe_logitavg_seed3 | yes | yes | best.pt | 1 | no | none |
| tsm_seed1 | yes | yes | best.pt | 7 | no | none |
| tsm_seed2 | yes | yes | best.pt | 1 | no | none |
| tsm_seed3 | yes | yes | best.pt | 1 | no | none |
| r3d_18_seed1 | yes | yes | best.pt | 5 | no | none |
| r3d_18_seed2 | yes | yes | best.pt | 8 | no | none |
| r3d_18_seed3 | yes | yes | best.pt | 5 | no | none |

## A2. Per run, per epoch

Subset AP is the early-stopping AP on the fixed validation subset (519
ground-truth boxes), original computation. Training loss is the mean
cross-entropy over the epoch's tubelets. Full precision in
`reports/epoch_traces.csv`; the tables are at the end of this report.

Three runs trained any epoch below the base rate, and none of their selected
epochs did. `r3d_18_seed1` and `r3d_18_seed3` stopped at epoch 10, whose row
records 1e-4, but no epoch of theirs trained at it. No run reached epoch 21,
so no epoch trained at 1e-5.

| run | selected epoch | epochs trained at a reduced rate | which epochs | rows whose logged lr is reduced |
| --- | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 4 | 0 | none | none |
| 2d_single_seed2 | 1 | 0 | none | none |
| 2d_single_seed3 | 1 | 0 | none | none |
| 2d_tframe_logitavg_seed1 | 9 | 4 | 11, 12, 13, 14 | 10, 11, 12, 13, 14 |
| 2d_tframe_logitavg_seed2 | 1 | 0 | none | none |
| 2d_tframe_logitavg_seed3 | 1 | 0 | none | none |
| tsm_seed1 | 7 | 2 | 11, 12 | 10, 11, 12 |
| tsm_seed2 | 1 | 0 | none | none |
| tsm_seed3 | 1 | 0 | none | none |
| r3d_18_seed1 | 5 | 0 | none | 10 |
| r3d_18_seed2 | 8 | 3 | 11, 12, 13 | 10, 11, 12, 13 |
| r3d_18_seed3 | 5 | 0 | none | 10 |

This bears on one sentence of `docs/STAGE_SCOPE.md` (Stage 2), which says the
3D arm "converges by epoch 2 and never reaches the first" learning-rate step.
All three `r3d_18` runs ran to epoch 10 or beyond, their selected epochs are
5, 8 and 5, and `r3d_18_seed2` trained epochs 11 to 13 at 1e-4. The sentence
is not consistent with these records. `docs/STAGE_SCOPE.md` was not edited.

## A3. Selected epoch against all other epochs

Per run: the selected epoch's subset AP, the mean and maximum subset AP over
every other epoch of the run, and the selected epoch's margin over each,
beside the plateau spread. The plateau spread is computed as
`tools/collate_runs.py` computes it, the sample standard deviation of subset
AP over the last five epochs. With patience 5 and no run reaching the
ceiling, the last five epochs are exactly the five after the selected epoch
in all twelve runs, so the plateau spread excludes the selected epoch.

Both margins are positive by construction, the selected epoch being the
run's maximum. All values are original computation, since per-epoch subset
scores were not saved (A5).

| run | selected epoch | epochs run | selected subset AP | mean, other epochs | max, other epochs | margin over mean | margin over max | plateau spread | margin over max below plateau spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1 (2d_single) seed 1 | 4 | 9 | 0.7098 | 0.6364 | 0.7009 | +0.0734 | +0.0089 | 0.0461 | yes |
| Arm 1 (2d_single) seed 2 | 1 | 6 | 0.7649 | 0.7088 | 0.7462 | +0.0561 | +0.0187 | 0.0363 | yes |
| Arm 1 (2d_single) seed 3 | 1 | 6 | 0.7292 | 0.6757 | 0.6989 | +0.0535 | +0.0303 | 0.0213 | no |
| Arm 2 (2d_tframe_logitavg) seed 1 | 9 | 14 | 0.6821 | 0.5737 | 0.6279 | +0.1084 | +0.0542 | 0.0056 | no |
| Arm 2 (2d_tframe_logitavg) seed 2 | 1 | 6 | 0.7599 | 0.6650 | 0.7010 | +0.0948 | +0.0589 | 0.0253 | no |
| Arm 2 (2d_tframe_logitavg) seed 3 | 1 | 6 | 0.7431 | 0.6930 | 0.7269 | +0.0502 | +0.0163 | 0.0235 | yes |
| Arm 3 (tsm) seed 1 | 7 | 12 | 0.7524 | 0.7211 | 0.7400 | +0.0313 | +0.0124 | 0.0133 | yes |
| Arm 3 (tsm) seed 2 | 1 | 6 | 0.7856 | 0.7434 | 0.7669 | +0.0422 | +0.0187 | 0.0231 | yes |
| Arm 3 (tsm) seed 3 | 1 | 6 | 0.7934 | 0.7404 | 0.7628 | +0.0530 | +0.0306 | 0.0259 | no |
| Arm 4 (r3d_18) seed 1 | 5 | 10 | 0.7946 | 0.7679 | 0.7863 | +0.0267 | +0.0084 | 0.0170 | yes |
| Arm 4 (r3d_18) seed 2 | 8 | 13 | 0.7765 | 0.7606 | 0.7745 | +0.0159 | +0.0020 | 0.0123 | yes |
| Arm 4 (r3d_18) seed 3 | 5 | 10 | 0.7970 | 0.7659 | 0.7908 | +0.0311 | +0.0062 | 0.0221 | yes |

Margin over max below plateau spread: 8 of 12 runs. Runs whose last five epochs are exactly the five after the selected epoch: 12 of 12. Selected epoch 1: 6 of 12.

## A4. Figure

`figures/epoch_traces.pdf` and `.png`. Top row: subset AP against epoch, one
panel per arm, three seeds each, raw values, no smoothing; the selected epoch
is marked with a star. Bottom row: training loss, same layout, on a
logarithmic axis. Dashed vertical lines at epochs 10 and 20 mark the
milestones. Each row shares one y axis across the four arms. The log scale and
the shared axes are presentation choices, not results.

## A5. Tie-grouped per-epoch subset AP

**Unavailable.** Per-epoch subset scores were not saved (A1), so per-epoch
subset AP cannot be recomputed with tied scores grouped, and whether any
run's selected epoch would change under grouping cannot be determined from
existing files.

## Per-epoch tables

### Arm 1 (2d_single) seed 1

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.6299 | 0.067241 | 1e-03 | 1e-03 |
| 2 | 0.6599 | 0.017555 | 1e-03 | 1e-03 |
| 3 | 0.5376 | 0.010147 | 1e-03 | 1e-03 |
| 4 | 0.7098 | 0.006549 | 1e-03 | 1e-03 |
| 5 | 0.5978 | 0.005901 | 1e-03 | 1e-03 |
| 6 | 0.6818 | 0.003970 | 1e-03 | 1e-03 |
| 7 | 0.6738 | 0.003546 | 1e-03 | 1e-03 |
| 8 | 0.7009 | 0.002215 | 1e-03 | 1e-03 |
| 9 | 0.6096 | 0.002125 | 1e-03 | 1e-03 |

### Arm 1 (2d_single) seed 2

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7649 | 0.067538 | 1e-03 | 1e-03 |
| 2 | 0.7287 | 0.016455 | 1e-03 | 1e-03 |
| 3 | 0.7188 | 0.011675 | 1e-03 | 1e-03 |
| 4 | 0.6989 | 0.006752 | 1e-03 | 1e-03 |
| 5 | 0.7462 | 0.005131 | 1e-03 | 1e-03 |
| 6 | 0.6515 | 0.003062 | 1e-03 | 1e-03 |

### Arm 1 (2d_single) seed 3

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7292 | 0.066627 | 1e-03 | 1e-03 |
| 2 | 0.6709 | 0.014485 | 1e-03 | 1e-03 |
| 3 | 0.6542 | 0.008575 | 1e-03 | 1e-03 |
| 4 | 0.6574 | 0.005186 | 1e-03 | 1e-03 |
| 5 | 0.6989 | 0.003774 | 1e-03 | 1e-03 |
| 6 | 0.6972 | 0.001904 | 1e-03 | 1e-03 |

### Arm 2 (2d_tframe_logitavg) seed 1

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.5012 | 0.082657 | 1e-03 | 1e-03 |
| 2 | 0.5841 | 0.022383 | 1e-03 | 1e-03 |
| 3 | 0.4085 | 0.014817 | 1e-03 | 1e-03 |
| 4 | 0.6142 | 0.010770 | 1e-03 | 1e-03 |
| 5 | 0.6192 | 0.009075 | 1e-03 | 1e-03 |
| 6 | 0.6279 | 0.005437 | 1e-03 | 1e-03 |
| 7 | 0.6176 | 0.004421 | 1e-03 | 1e-03 |
| 8 | 0.5076 | 0.002901 | 1e-03 | 1e-03 |
| 9 | 0.6821 | 0.003224 | 1e-03 | 1e-03 |
| 10 | 0.5909 | 0.002359 | 1e-03 | 1e-04 |
| 11 | 0.5920 | 0.001718 | 1e-04 | 1e-04 |
| 12 | 0.5946 | 0.001128 | 1e-04 | 1e-04 |
| 13 | 0.5958 | 0.001064 | 1e-04 | 1e-04 |
| 14 | 0.6050 | 0.000892 | 1e-04 | 1e-04 |

### Arm 2 (2d_tframe_logitavg) seed 2

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7599 | 0.080812 | 1e-03 | 1e-03 |
| 2 | 0.6661 | 0.020355 | 1e-03 | 1e-03 |
| 3 | 0.6734 | 0.013617 | 1e-03 | 1e-03 |
| 4 | 0.7010 | 0.008457 | 1e-03 | 1e-03 |
| 5 | 0.6515 | 0.007975 | 1e-03 | 1e-03 |
| 6 | 0.6332 | 0.005619 | 1e-03 | 1e-03 |

### Arm 2 (2d_tframe_logitavg) seed 3

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7431 | 0.083084 | 1e-03 | 1e-03 |
| 2 | 0.6633 | 0.019504 | 1e-03 | 1e-03 |
| 3 | 0.6806 | 0.011484 | 1e-03 | 1e-03 |
| 4 | 0.6979 | 0.008450 | 1e-03 | 1e-03 |
| 5 | 0.6962 | 0.005754 | 1e-03 | 1e-03 |
| 6 | 0.7269 | 0.004508 | 1e-03 | 1e-03 |

### Arm 3 (tsm) seed 1

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7140 | 0.093351 | 1e-03 | 1e-03 |
| 2 | 0.6837 | 0.016451 | 1e-03 | 1e-03 |
| 3 | 0.7277 | 0.011346 | 1e-03 | 1e-03 |
| 4 | 0.7224 | 0.008089 | 1e-03 | 1e-03 |
| 5 | 0.7210 | 0.005717 | 1e-03 | 1e-03 |
| 6 | 0.7182 | 0.004852 | 1e-03 | 1e-03 |
| 7 | 0.7524 | 0.003487 | 1e-03 | 1e-03 |
| 8 | 0.7394 | 0.003149 | 1e-03 | 1e-03 |
| 9 | 0.7400 | 0.002302 | 1e-03 | 1e-03 |
| 10 | 0.7075 | 0.002237 | 1e-03 | 1e-04 |
| 11 | 0.7263 | 0.000965 | 1e-04 | 1e-04 |
| 12 | 0.7312 | 0.000740 | 1e-04 | 1e-04 |

### Arm 3 (tsm) seed 2

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7856 | 0.099991 | 1e-03 | 1e-03 |
| 2 | 0.7669 | 0.020725 | 1e-03 | 1e-03 |
| 3 | 0.7461 | 0.009540 | 1e-03 | 1e-03 |
| 4 | 0.7647 | 0.007555 | 1e-03 | 1e-03 |
| 5 | 0.7199 | 0.005714 | 1e-03 | 1e-03 |
| 6 | 0.7196 | 0.003735 | 1e-03 | 1e-03 |

### Arm 3 (tsm) seed 3

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7934 | 0.104579 | 1e-03 | 1e-03 |
| 2 | 0.7628 | 0.017714 | 1e-03 | 1e-03 |
| 3 | 0.7318 | 0.009014 | 1e-03 | 1e-03 |
| 4 | 0.6992 | 0.006931 | 1e-03 | 1e-03 |
| 5 | 0.7588 | 0.006010 | 1e-03 | 1e-03 |
| 6 | 0.7495 | 0.003630 | 1e-03 | 1e-03 |

### Arm 4 (r3d_18) seed 1

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7808 | 0.089738 | 1e-03 | 1e-03 |
| 2 | 0.7863 | 0.013202 | 1e-03 | 1e-03 |
| 3 | 0.7795 | 0.007954 | 1e-03 | 1e-03 |
| 4 | 0.7666 | 0.005673 | 1e-03 | 1e-03 |
| 5 | 0.7946 | 0.004001 | 1e-03 | 1e-03 |
| 6 | 0.7431 | 0.003423 | 1e-03 | 1e-03 |
| 7 | 0.7470 | 0.002320 | 1e-03 | 1e-03 |
| 8 | 0.7810 | 0.002323 | 1e-03 | 1e-03 |
| 9 | 0.7743 | 0.002023 | 1e-03 | 1e-03 |
| 10 | 0.7525 | 0.001190 | 1e-03 | 1e-04 |

### Arm 4 (r3d_18) seed 2

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7473 | 0.089316 | 1e-03 | 1e-03 |
| 2 | 0.7639 | 0.013239 | 1e-03 | 1e-03 |
| 3 | 0.7620 | 0.008252 | 1e-03 | 1e-03 |
| 4 | 0.7608 | 0.005940 | 1e-03 | 1e-03 |
| 5 | 0.7479 | 0.004302 | 1e-03 | 1e-03 |
| 6 | 0.7745 | 0.003848 | 1e-03 | 1e-03 |
| 7 | 0.7694 | 0.003413 | 1e-03 | 1e-03 |
| 8 | 0.7765 | 0.002564 | 1e-03 | 1e-03 |
| 9 | 0.7702 | 0.001730 | 1e-03 | 1e-03 |
| 10 | 0.7406 | 0.002029 | 1e-03 | 1e-04 |
| 11 | 0.7559 | 0.000934 | 1e-04 | 1e-04 |
| 12 | 0.7662 | 0.000909 | 1e-04 | 1e-04 |
| 13 | 0.7683 | 0.000856 | 1e-04 | 1e-04 |

### Arm 4 (r3d_18) seed 3

| epoch | subset AP | training loss | lr in force | lr logged |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.7812 | 0.086798 | 1e-03 | 1e-03 |
| 2 | 0.7689 | 0.012804 | 1e-03 | 1e-03 |
| 3 | 0.7905 | 0.007967 | 1e-03 | 1e-03 |
| 4 | 0.7045 | 0.005258 | 1e-03 | 1e-03 |
| 5 | 0.7970 | 0.004129 | 1e-03 | 1e-03 |
| 6 | 0.7793 | 0.002744 | 1e-03 | 1e-03 |
| 7 | 0.7706 | 0.001915 | 1e-03 | 1e-03 |
| 8 | 0.7751 | 0.001544 | 1e-03 | 1e-03 |
| 9 | 0.7908 | 0.001039 | 1e-03 | 1e-03 |
| 10 | 0.7324 | 0.000855 | 1e-03 | 1e-04 |
