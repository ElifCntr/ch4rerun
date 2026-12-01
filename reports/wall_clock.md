# Training wall clock: what the three totals contain

1 December 2026. Read only; no model was run and no score file was opened.
Reproduce with `python tools/wall_clock.py`. Artefacts:
`reports/wall_clock.csv` (per run, seconds) and `reports/wall_clock.log`.

## What each total is, and where it is recorded

| total | runs | recorded in |
| --- | --- | --- |
| 27.7 h | the twelve pretrained runs, `runs/<tag>/` | `reports/matrix_results.txt`, last line |
| 47.9 h | the twelve from-scratch runs, `runs_scratch/<tag>/` | `reports/scratch/matrix_results.txt`, last line |
| 12.2 h | the nine from-scratch 2D runs, `runs_scratch/` without `r3d_18` | **no committed file**; it reproduces as 12.1522 h from the same `epochs.csv` files, and this report is now its committed record |

All three are the same quantity, computed as `tools/collate_runs.py:240-244`
computes it: the sum, over every epoch of every run in the group, of `train_s`
plus `eval_s` from `epochs.csv`. The script re-derives each and asserts it at
the printed precision, and asserts the run count and figure printed in both
committed files.

**Included**, per epoch:

- `train_s`, `tools/train_arm.py:198-208`: the training loop over the
  DataLoader, from before the first batch is fetched to after the last
  optimiser step, so it includes batch loading and host-to-device transfer.
- `eval_s`, `tools/train_arm.py:211-218`: the early-stopping evaluation on
  the fixed validation subset (519 ground-truth boxes), including the
  streaming decode of the subset frames, the forward passes, the subset AP
  and the subset ceiling.

Both are rounded to 0.1 s when written (`tools/train_arm.py:230`) and the
totals sum the rounded values.

**Excluded**: process start-up, dataset and proposal loading, annotation
reading, model construction and the pretrained-weights preflight, the
scheduler step (`:209`), the checkpoint write (`:220-224`, after `eval_s` is
taken), the CSV write, the end-of-run full validation pass and its score
and summary files (`:239-269`), and any gap between queued runs.

## The decomposition

Since each total is by definition the sum of `train_s` and `eval_s`, the
end-of-run full pass contributes nothing to it and the remainder is zero.

| runs | quoted total, h | recorded in | runs | sum train_s, s | h | sum eval_s, s | h | train + eval, s | h | full pass included, s | remainder, s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pretrained twelve | 27.7 | `reports/matrix_results.txt` | 12 | 63850.2 | 17.7362 | 36046.9 | 10.0130 | 99897.1 | 27.7492 | 0 | 0 |
| scratch twelve | 47.9 | `reports/scratch/matrix_results.txt` | 12 | 111282.5 | 30.9118 | 61130.6 | 16.9807 | 172413.1 | 47.8925 | 0 | 0 |
| scratch 2D nine | 12.2 | no committed file | 9 | 20612.3 | 5.7256 | 23135.5 | 6.4265 | 43747.8 | 12.1522 | 0 | 0 |

## What the totals leave out, where a trace exists

Two excluded quantities can be measured for some runs from files on disk.
Neither is in the totals above.

- **End-of-run full validation pass**: the gap between the modification time
  of `epochs.csv`, last flushed after the final epoch, and of `summary.json`,
  written after the full pass and its score file. It therefore also contains
  the checkpoint reload and the writing of `val_scores.npz`. Modification
  times are filesystem metadata, not committed artefacts; this script records
  the values it read in `reports/wall_clock.csv`.
  **Unavailable for the nine from-scratch 2D runs**: every file in their
  directories carries a modification time within one second of 2026-08-23
  20:04:54, the time also carried by the preserved files in
  `runs_terminated/` (`runs_terminated/README.md`), so the gap between
  `epochs.csv` and `summary.json` is under one second and is not a trace of
  the pass. Why these times coincide is not recorded.
- **Elapsed run time**: start to end of the training process, from
  `runs/queue.log`, which timestamps nine pretrained runs (`tsm`,
  `2d_tframe_logitavg`, `2d_single`). **Unavailable for the three pretrained
  `r3d_18` runs**, which had finished before the queue started and were
  skipped by it, and **for all twelve from-scratch runs**, whose console logs
  carry no timestamps. The remainder is elapsed minus `train_s`, `eval_s` and
  the full pass: start-up, loading, preflight, checkpoint writes and the
  other excluded items above.

| runs | runs with a full-pass trace | sum of traced full passes, s | h | runs with elapsed time |
| --- | ---: | ---: | ---: | ---: |
| pretrained twelve | 12 of 12 | 35003.8 | 9.7233 | 9 of 12 |
| scratch twelve | 3 of 12 | 19048.7 | 5.2913 | 0 of 12 |
| scratch 2D nine | 0 of 9 | unavailable | unavailable | 0 of 9 |

For the nine runs with all four parts:

| runs with all four parts | train_s | eval_s | full pass | remainder | elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9 pretrained runs in runs/queue.log | 13315.8 | 14950.6 | 15939.0 | 366.6 | 44572.0 |

## Per run, seconds

| run | epochs | sum train_s | sum eval_s | full pass, mtime gap | elapsed, queue.log | remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 9 | 288.0 | 795.4 | 567.1 | 1691.0 | 40.5 |
| 2d_single_seed2 | 6 | 193.4 | 531.2 | 569.4 | 1334.0 | 40.0 |
| 2d_single_seed3 | 6 | 196.0 | 533.4 | 570.5 | 1341.0 | 41.1 |
| 2d_tframe_logitavg_seed1 | 14 | 3143.3 | 3607.0 | 2307.0 | 9099.0 | 41.7 |
| 2d_tframe_logitavg_seed2 | 6 | 1341.6 | 1533.1 | 2312.2 | 5227.0 | 40.1 |
| 2d_tframe_logitavg_seed3 | 6 | 1342.2 | 1538.1 | 2302.6 | 5224.0 | 41.1 |
| tsm_seed1 | 12 | 3411.5 | 3209.8 | 2446.2 | 9109.0 | 41.5 |
| tsm_seed2 | 6 | 1699.8 | 1601.0 | 2429.2 | 5770.0 | 40.0 |
| tsm_seed3 | 6 | 1700.0 | 1601.6 | 2434.8 | 5777.0 | 40.6 |
| r3d_18_seed1 | 10 | 15366.9 | 6437.3 | 6361.1 | unavailable | unavailable |
| r3d_18_seed2 | 13 | 19810.2 | 8317.5 | 6327.9 | unavailable | unavailable |
| r3d_18_seed3 | 10 | 15357.3 | 6341.5 | 6375.8 | unavailable | unavailable |
| scratch 2d_single_seed1 | 12 | 395.6 | 1158.7 | unavailable | unavailable | unavailable |
| scratch 2d_single_seed2 | 13 | 421.6 | 1166.6 | unavailable | unavailable | unavailable |
| scratch 2d_single_seed3 | 9 | 292.0 | 808.9 | unavailable | unavailable | unavailable |
| scratch 2d_tframe_logitavg_seed1 | 9 | 2020.1 | 2313.9 | unavailable | unavailable | unavailable |
| scratch 2d_tframe_logitavg_seed2 | 13 | 2902.3 | 3355.0 | unavailable | unavailable | unavailable |
| scratch 2d_tframe_logitavg_seed3 | 12 | 2678.0 | 3101.9 | unavailable | unavailable | unavailable |
| scratch tsm_seed1 | 14 | 3979.6 | 3747.6 | unavailable | unavailable | unavailable |
| scratch tsm_seed2 | 17 | 4814.5 | 4548.8 | unavailable | unavailable | unavailable |
| scratch tsm_seed3 | 11 | 3108.6 | 2934.1 | unavailable | unavailable | unavailable |
| scratch r3d_18_seed1 | 21 | 32310.6 | 13551.6 | 6357.6 | unavailable | unavailable |
| scratch r3d_18_seed2 | 14 | 21521.1 | 9013.3 | 6346.5 | unavailable | unavailable |
| scratch r3d_18_seed3 | 24 | 36838.5 | 15430.2 | 6344.6 | unavailable | unavailable |
