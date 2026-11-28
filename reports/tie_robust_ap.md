# Tie-robust average precision

28 November 2026. Report only. No model was run, no video or annotation file
was opened, and no checkpoint or threshold was changed. The scores come from
the existing score files. Every committed AP and every committed threshold
was recomputed with the committed functions and asserted equal before
anything else was reported.

Reproduce with `python tools/tie_robust_ap.py`. Unit tests:
`python -m pytest tests/test_tie_ap.py`. Artefacts:

- `reports/tie_robust_ap.log`, every table below as generated
- `reports/tie_robust_ap.csv`, the AP of every run, source and scope at full
  precision
- `reports/tie_robust_thresholds.csv`, threshold selection under each tie
  treatment, with test TP and FP at each candidate threshold

## Scope: which runs and which files

There are 24 runs: the 12 pretrained runs in `runs/` and the 12 from-scratch
runs in `runs_scratch/`. Four score sources exist, and all are used:

| source | file | runs | committed AP read from |
| --- | --- | --- | --- |
| val, training pass | `runs/<tag>/val_scores.npz` | 12 pretrained | `runs/<tag>/summary.json` |
| val, training pass | `runs_scratch/<tag>/val_scores.npz` | 12 scratch | `runs_scratch/<tag>/summary.json` |
| val, final pass | `reports/val_final_scores.npz` | 12 pretrained | `reports/val_final_results.json` |
| test, final pass | `reports/test_final_scores.npz` | 12 pretrained | `reports/test_final_results.json` |

The two pretrained validation sources are separate forward passes over the
same proposals, in the same order, with the same labels. Their scores differ
by up to 1.26e-05 in `2d_single_seed1`. The operating thresholds were
selected on the training-pass file (`tools/evaluate_final.py:235`, `:253-254`).

**Unavailable: test AP for the 12 scratch runs.** No test score file exists
for them, because the single test pass scored the pretrained checkpoints
only. The probe `runs_flipfix/2d_single_seed2` is not one of the 24 and is not
included.

## 1. What the score files store

**Probabilities, stored as float64.** Each value is the class-1 softmax of
the model output, `torch.softmax(model(xb).float(), dim=1)[:, 1]`
(`tools/evaluate_final.py:136`; `src/streaming_eval.py:102-103` on the
training-time path). The softmax is computed in float32 and the values are
widened to float64 when the Python lists become arrays
(`tools/evaluate_final.py:146`, `:196`; `src/streaming_eval.py:104`, `:158`). Every stored
value is exactly representable in float32, which was checked for every array.
No logits are stored, so a finer ordering cannot be recovered from these
files.

The ties follow from float32 saturation: the maximum is exactly 1.0 in most
arrays, and the count of values at exactly 1.0 ranges from 0 to 4,401 per
array. The full table, with min, max, count at 1.0 and distinct values per
array:

| file | array | dtype | every value exact in float32 | min | max | values exactly 1.0 | distinct values | values |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reports/val_final_scores.npz | 2d_single_seed1 | float64 | True | 2.847253821602891e-10 | 1.0 | 88 | 643251 | 712925 |
| reports/val_final_scores.npz | 2d_single_seed2 | float64 | True | 2.3035924812120356e-07 | 0.999998927116394 | 0 | 629677 | 712925 |
| reports/val_final_scores.npz | 2d_single_seed3 | float64 | True | 2.510600324967527e-06 | 0.9999996423721313 | 0 | 632037 | 712925 |
| reports/val_final_scores.npz | 2d_tframe_logitavg_seed1 | float64 | True | 9.183390159428484e-10 | 1.0 | 2349 | 682560 | 712925 |
| reports/val_final_scores.npz | 2d_tframe_logitavg_seed2 | float64 | True | 2.732173243202851e-06 | 1.0 | 172 | 683324 | 712925 |
| reports/val_final_scores.npz | 2d_tframe_logitavg_seed3 | float64 | True | 3.4272961784154177e-06 | 1.0 | 224 | 684867 | 712925 |
| reports/val_final_scores.npz | tsm_seed1 | float64 | True | 1.8599966011834113e-08 | 1.0 | 704 | 670189 | 712925 |
| reports/val_final_scores.npz | tsm_seed2 | float64 | True | 5.65690754683601e-07 | 1.0 | 46 | 678189 | 712925 |
| reports/val_final_scores.npz | tsm_seed3 | float64 | True | 1.299419409406255e-06 | 1.0 | 4 | 675337 | 712925 |
| reports/val_final_scores.npz | r3d_18_seed1 | float64 | True | 3.5307590184885385e-11 | 1.0 | 68 | 675849 | 712925 |
| reports/val_final_scores.npz | r3d_18_seed2 | float64 | True | 9.87966652932215e-13 | 1.0 | 596 | 692334 | 712925 |
| reports/val_final_scores.npz | r3d_18_seed3 | float64 | True | 1.659742482340576e-11 | 1.0 | 83 | 685806 | 712925 |
| reports/test_final_scores.npz | 2d_single_seed1 | float64 | True | 3.661890235484577e-11 | 1.0 | 170 | 2082386 | 2563843 |
| reports/test_final_scores.npz | 2d_single_seed2 | float64 | True | 5.819325821221355e-08 | 0.9999983310699463 | 0 | 2049026 | 2563843 |
| reports/test_final_scores.npz | 2d_single_seed3 | float64 | True | 8.412497720655665e-08 | 0.9999998807907104 | 0 | 2018545 | 2563843 |
| reports/test_final_scores.npz | 2d_tframe_logitavg_seed1 | float64 | True | 9.224429553533753e-11 | 1.0 | 4401 | 2324311 | 2563843 |
| reports/test_final_scores.npz | 2d_tframe_logitavg_seed2 | float64 | True | 2.602519657557423e-07 | 1.0 | 448 | 2258907 | 2563843 |
| reports/test_final_scores.npz | 2d_tframe_logitavg_seed3 | float64 | True | 5.02712822481044e-08 | 1.0 | 611 | 2261977 | 2563843 |
| reports/test_final_scores.npz | tsm_seed1 | float64 | True | 4.527747066163101e-09 | 1.0 | 1937 | 2236418 | 2563843 |
| reports/test_final_scores.npz | tsm_seed2 | float64 | True | 2.7405729241536392e-08 | 1.0 | 120 | 2211333 | 2563843 |
| reports/test_final_scores.npz | tsm_seed3 | float64 | True | 2.659549558359231e-08 | 1.0 | 119 | 2161735 | 2563843 |
| reports/test_final_scores.npz | r3d_18_seed1 | float64 | True | 1.883899394990174e-13 | 1.0 | 250 | 2192362 | 2563843 |
| reports/test_final_scores.npz | r3d_18_seed2 | float64 | True | 3.4311873207590847e-15 | 1.0 | 1747 | 2331177 | 2563843 |
| reports/test_final_scores.npz | r3d_18_seed3 | float64 | True | 6.252394028948352e-14 | 1.0 | 310 | 2256388 | 2563843 |
| runs/2d_single_seed1/val_scores.npz | scores | float64 | True | 2.847242996928401e-10 | 1.0 | 88 | 643363 | 712925 |
| runs/2d_single_seed2/val_scores.npz | scores | float64 | True | 2.3036055551983736e-07 | 0.999998927116394 | 0 | 629620 | 712925 |
| runs/2d_single_seed3/val_scores.npz | scores | float64 | True | 2.5106025987042813e-06 | 0.9999996423721313 | 0 | 632325 | 712925 |
| runs/2d_tframe_logitavg_seed1/val_scores.npz | scores | float64 | True | 9.183390159428484e-10 | 1.0 | 2349 | 682559 | 712925 |
| runs/2d_tframe_logitavg_seed2/val_scores.npz | scores | float64 | True | 2.732173243202851e-06 | 1.0 | 172 | 683332 | 712925 |
| runs/2d_tframe_logitavg_seed3/val_scores.npz | scores | float64 | True | 3.4272961784154177e-06 | 1.0 | 224 | 684865 | 712925 |
| runs/tsm_seed1/val_scores.npz | scores | float64 | True | 1.8599966011834113e-08 | 1.0 | 704 | 670188 | 712925 |
| runs/tsm_seed2/val_scores.npz | scores | float64 | True | 5.65690754683601e-07 | 1.0 | 46 | 678190 | 712925 |
| runs/tsm_seed3/val_scores.npz | scores | float64 | True | 1.299419409406255e-06 | 1.0 | 4 | 675333 | 712925 |
| runs/r3d_18_seed1/val_scores.npz | scores | float64 | True | 3.530765610437747e-11 | 1.0 | 68 | 675932 | 712925 |
| runs/r3d_18_seed2/val_scores.npz | scores | float64 | True | 9.87966652932215e-13 | 1.0 | 596 | 692265 | 712925 |
| runs/r3d_18_seed3/val_scores.npz | scores | float64 | True | 1.659748900817437e-11 | 1.0 | 83 | 685915 | 712925 |
| runs_scratch/2d_single_seed1/val_scores.npz | scores | float64 | True | 1.3400386486214777e-14 | 0.9999997615814209 | 0 | 656084 | 712925 |
| runs_scratch/2d_single_seed2/val_scores.npz | scores | float64 | True | 8.937191264823952e-12 | 0.9999983310699463 | 0 | 657065 | 712925 |
| runs_scratch/2d_single_seed3/val_scores.npz | scores | float64 | True | 3.134874521429354e-12 | 0.9999817609786987 | 0 | 663531 | 712925 |
| runs_scratch/2d_tframe_logitavg_seed1/val_scores.npz | scores | float64 | True | 2.6159996391328377e-09 | 0.9999998807907104 | 0 | 697280 | 712925 |
| runs_scratch/2d_tframe_logitavg_seed2/val_scores.npz | scores | float64 | True | 1.0249345816504274e-09 | 1.0 | 576 | 697957 | 712925 |
| runs_scratch/2d_tframe_logitavg_seed3/val_scores.npz | scores | float64 | True | 2.1337891098482942e-07 | 1.0 | 724 | 697425 | 712925 |
| runs_scratch/tsm_seed1/val_scores.npz | scores | float64 | True | 1.0467206124076256e-07 | 1.0 | 245 | 694725 | 712925 |
| runs_scratch/tsm_seed2/val_scores.npz | scores | float64 | True | 3.662650044367055e-12 | 0.9999997615814209 | 0 | 692935 | 712925 |
| runs_scratch/tsm_seed3/val_scores.npz | scores | float64 | True | 8.964554359253141e-13 | 1.0 | 18 | 696176 | 712925 |
| runs_scratch/r3d_18_seed1/val_scores.npz | scores | float64 | True | 1.352224064600678e-14 | 1.0 | 159 | 689102 | 712925 |
| runs_scratch/r3d_18_seed2/val_scores.npz | scores | float64 | True | 1.2665289823854398e-12 | 1.0 | 941 | 692511 | 712925 |
| runs_scratch/r3d_18_seed3/val_scores.npz | scores | float64 | True | 1.5474830048682018e-16 | 1.0 | 666 | 695862 | 712925 |

## 2. Grouped AP

Implemented in `src/tie_ap.py`. `src/metrics.py` is not modified.

- **Grouped AP** (`grouped_average_precision`): one precision-recall point per
  distinct score, taken after every proposal at that score is admitted, with
  the same all-point interpolation as `src/metrics.py:84-87`. It does not
  depend on the order inside a tie, and it is what a threshold on the score
  can actually realise.
- **Tie-ordered AP** (`tie_ordered_average_precision`): the committed
  function unchanged, called on input presorted by (-score, label). The
  stable sort at `src/metrics.py:73` then keeps positives first or negatives
  first inside every tie. These two are the largest and smallest AP the
  committed function can return over all tie orders, because each positive
  then sits at its earliest or latest possible rank.

The committed AP is one tie order (the order of the score file), so it lies
inside those bounds. This is asserted for all 192 rows. **Grouped AP is not a
tie order and is not bounded by them.** A tie made up only of positives
credits every member at the group-end precision, which is above what any
per-item order credits the earlier members. The first run of the script
asserted the bound for grouped AP as well, and it failed on 21 rows, by up to
5.69e-05 (`r3d_18_seed1` scratch, fisheye, val training pass), for exactly
this reason. Grouped AP falls below the negatives-first bound in no row. The assertion was corrected rather than the result.

Unit tests, `tests/test_tie_ap.py`, 6 passing:

- on three seeded tie-free inputs of 20,000 proposals, with ignored
  proposals and unproposed boxes in the denominator, grouped AP equals
  `metrics.average_precision` to within 1e-12, and both tie orders equal it
  exactly;
- a hand-worked tie gives 1/4 + 1/3 grouped, 1/2 + 1/3 positives first and
  1/4 + 1/3 negatives first;
- grouped AP is invariant to permutation on a heavily tied input, and the
  committed AP lies within the two bounds;
- a two-positive tie gives a grouped AP of 2/3, above the positives-first
  bound of 7/12;
- ignored proposals are dropped.

## 3. AP for every run

AP to six decimal places; full precision in `reports/tie_robust_ap.csv`.
"Bound spread" is positives first minus negatives first.

### Where tie treatment matters

Rows where grouped minus committed, or the bound spread, reaches 1e-4
(listed from `reports/tie_robust_ap.csv`):

| source | run | scope | committed | grouped | positives first | negatives first |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| test | 2d_tframe_logitavg_seed1 | all | 0.643642 | 0.636090 | 0.684792 | 0.557527 |
| test | 2d_tframe_logitavg_seed1 | industrial | 0.543735 | 0.507876 | 0.564431 | 0.434610 |
| test | 2d_tframe_logitavg_seed1 | meadow | 0.864236 | 0.842800 | 0.882401 | 0.761367 |
| val, both passes | 2d_tframe_logitavg_seed1 | all | 0.702723 | 0.682704 | 0.716574 | 0.627915 |
| val, both passes | 2d_tframe_logitavg_seed1 | meadow | 0.475025 | 0.458032 | 0.534083 | 0.388507 |
| val, both passes | 2d_tframe_logitavg_seed1 | gopro_fisheye | 0.464563 | 0.462107 | 0.464587 | 0.452251 |
| val, both passes | 2d_tframe_logitavg_seed2 | meadow | 0.568477 | 0.568472 | 0.568593 | 0.568439 |
| val, both passes | tsm_seed1 | all | 0.753278 | 0.753310 | 0.753514 | 0.752356 |
| val, both passes | tsm_seed1 | meadow | 0.597452 | 0.597631 | 0.598171 | 0.595433 |
| val, both passes | r3d_18_seed2 | all | 0.773377 | 0.773360 | 0.773605 | 0.772422 |
| val, both passes | r3d_18_seed2 | meadow | 0.741889 | 0.741951 | 0.742586 | 0.739649 |

The two pretrained validation passes agree on every row above to six decimal
places. Fourteen scratch rows also reach 1e-4, all in
`2d_tframe_logitavg_seed2`, `2d_tframe_logitavg_seed3` and the three `r3d_18`
seeds. The largest scratch difference between grouped and committed is
0.001070 (`2d_tframe_logitavg_seed3`, fisheye) and the largest scratch spread
is 0.008842 (`r3d_18_seed2`, meadow). No other test row reaches 1e-4.

One run carries almost all of the effect. On test, `2d_tframe_logitavg_seed1`
industrial AP is 0.543735 as committed and 0.507876 grouped, a difference of
0.035859, and any tie order could have returned anything from 0.434610 to
0.564431.

### Arm means across three seeds

Mean and sample standard deviation, as `tools/evaluate_final.py` prints
them. Only rows whose difference does not round to zero at four decimal
places are listed; every other arm, scope and source agrees to four decimal
places. The full table is in `reports/tie_robust_ap.log`.

| source | arm | scope | committed | grouped | grouped minus committed |
| --- | --- | --- | ---: | ---: | ---: |
| val, training pass, pretrained | 2d_tframe_logitavg | all | 0.7407 +/- 0.0340 | 0.7340 +/- 0.0453 | -0.0067 |
| val, training pass, pretrained | 2d_tframe_logitavg | gopro_fisheye | 0.4654 +/- 0.0007 | 0.4646 +/- 0.0021 | -0.0008 |
| val, training pass, pretrained | 2d_tframe_logitavg | meadow | 0.5140 +/- 0.0486 | 0.5084 +/- 0.0559 | -0.0057 |
| val, training pass, pretrained | tsm | meadow | 0.6401 +/- 0.0384 | 0.6402 +/- 0.0383 | +0.0001 |
| val, training pass, scratch | 2d_tframe_logitavg | all | 0.6950 +/- 0.0166 | 0.6946 +/- 0.0166 | -0.0004 |
| val, training pass, scratch | 2d_tframe_logitavg | gopro_fisheye | 0.3009 +/- 0.0388 | 0.3013 +/- 0.0383 | +0.0004 |
| val, training pass, scratch | 2d_tframe_logitavg | meadow | 0.4135 +/- 0.0424 | 0.4130 +/- 0.0426 | -0.0004 |
| val, training pass, scratch | r3d_18 | all | 0.7929 +/- 0.0098 | 0.7923 +/- 0.0099 | -0.0007 |
| val, training pass, scratch | r3d_18 | gopro_fisheye | 0.4471 +/- 0.0064 | 0.4469 +/- 0.0063 | -0.0003 |
| val, training pass, scratch | r3d_18 | meadow | 0.6674 +/- 0.0182 | 0.6674 +/- 0.0183 | +0.0001 |
| val, final pass, pretrained | 2d_tframe_logitavg | all | 0.7407 +/- 0.0340 | 0.7340 +/- 0.0453 | -0.0067 |
| val, final pass, pretrained | 2d_tframe_logitavg | gopro_fisheye | 0.4654 +/- 0.0007 | 0.4646 +/- 0.0021 | -0.0008 |
| val, final pass, pretrained | 2d_tframe_logitavg | meadow | 0.5140 +/- 0.0486 | 0.5084 +/- 0.0559 | -0.0057 |
| val, final pass, pretrained | tsm | meadow | 0.6401 +/- 0.0384 | 0.6402 +/- 0.0383 | +0.0001 |
| test, final pass, pretrained | 2d_tframe_logitavg | all | 0.6892 +/- 0.0395 | 0.6866 +/- 0.0438 | -0.0025 |
| test, final pass, pretrained | 2d_tframe_logitavg | industrial | 0.5868 +/- 0.0376 | 0.5749 +/- 0.0582 | -0.0120 |
| test, final pass, pretrained | 2d_tframe_logitavg | meadow | 0.8721 +/- 0.0103 | 0.8650 +/- 0.0207 | -0.0071 |

Judgement, not a result: Arm 2's position relative to the other arms is the
only arm-level comparison that tie treatment could move, and it is the arm
with the largest seed spread under either treatment.

A consequence for the median-seed choice recorded in
`reports/val_scene_diagnostic.md` section D. Under grouped AP the meadow
validation AP of Arm 4 is 0.751335, 0.741951 and 0.741923 for seeds 1 to 3, so
its median seed is **seed 2**, not the seed 3 of the committed order. Arm 2's
median meadow seed under grouped AP stays seed 3 (0.458032, 0.568472,
0.498574).

### Full tables

**Val, training pass, pretrained** (the threshold source)

| run | scope | committed | grouped | ties positives first | ties negatives first | grouped minus committed | bound spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | all | 0.716043 | 0.716041 | 0.716053 | 0.716040 | -0.000003 | 0.000013 |
| 2d_single_seed1 | gopro_fisheye | 0.465262 | 0.465262 | 0.465262 | 0.465262 | +0.000000 | 0.000000 |
| 2d_single_seed1 | industrial | 0.941703 | 0.941713 | 0.941709 | 0.941703 | +0.000010 | 0.000006 |
| 2d_single_seed1 | meadow | 0.545062 | 0.545062 | 0.545075 | 0.545060 | -0.000001 | 0.000014 |
| 2d_single_seed2 | all | 0.770826 | 0.770826 | 0.770826 | 0.770826 | -0.000000 | 0.000000 |
| 2d_single_seed2 | gopro_fisheye | 0.463620 | 0.463620 | 0.463620 | 0.463620 | -0.000000 | 0.000000 |
| 2d_single_seed2 | industrial | 0.965782 | 0.965782 | 0.965782 | 0.965782 | +0.000000 | 0.000000 |
| 2d_single_seed2 | meadow | 0.666541 | 0.666541 | 0.666541 | 0.666541 | +0.000000 | 0.000000 |
| 2d_single_seed3 | all | 0.732298 | 0.732297 | 0.732299 | 0.732296 | -0.000002 | 0.000003 |
| 2d_single_seed3 | gopro_fisheye | 0.465798 | 0.465798 | 0.465798 | 0.465798 | +0.000000 | 0.000000 |
| 2d_single_seed3 | industrial | 0.956929 | 0.956929 | 0.956930 | 0.956929 | +0.000001 | 0.000001 |
| 2d_single_seed3 | meadow | 0.574322 | 0.574319 | 0.574328 | 0.574319 | -0.000003 | 0.000009 |
| 2d_tframe_logitavg_seed1 | all | 0.702723 | 0.682704 | 0.716574 | 0.627915 | -0.020019 | 0.088659 |
| 2d_tframe_logitavg_seed1 | gopro_fisheye | 0.464563 | 0.462107 | 0.464587 | 0.452251 | -0.002456 | 0.012336 |
| 2d_tframe_logitavg_seed1 | industrial | 0.973427 | 0.973421 | 0.973446 | 0.973419 | -0.000006 | 0.000026 |
| 2d_tframe_logitavg_seed1 | meadow | 0.475025 | 0.458032 | 0.534083 | 0.388507 | -0.016992 | 0.145577 |
| 2d_tframe_logitavg_seed2 | all | 0.768320 | 0.768316 | 0.768346 | 0.768310 | -0.000004 | 0.000036 |
| 2d_tframe_logitavg_seed2 | gopro_fisheye | 0.466006 | 0.466006 | 0.466006 | 0.466006 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed2 | industrial | 0.975638 | 0.975638 | 0.975638 | 0.975638 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed2 | meadow | 0.568477 | 0.568472 | 0.568593 | 0.568439 | -0.000005 | 0.000154 |
| 2d_tframe_logitavg_seed3 | all | 0.751001 | 0.750994 | 0.751011 | 0.750992 | -0.000007 | 0.000018 |
| 2d_tframe_logitavg_seed3 | gopro_fisheye | 0.465605 | 0.465605 | 0.465605 | 0.465605 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed3 | industrial | 0.977387 | 0.977387 | 0.977387 | 0.977387 | -0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed3 | meadow | 0.498594 | 0.498574 | 0.498644 | 0.498567 | -0.000020 | 0.000077 |
| tsm_seed1 | all | 0.753278 | 0.753310 | 0.753514 | 0.752356 | +0.000032 | 0.001158 |
| tsm_seed1 | gopro_fisheye | 0.466401 | 0.466401 | 0.466401 | 0.466401 | +0.000000 | 0.000000 |
| tsm_seed1 | industrial | 0.959899 | 0.959898 | 0.959901 | 0.959898 | -0.000001 | 0.000003 |
| tsm_seed1 | meadow | 0.597452 | 0.597631 | 0.598171 | 0.595433 | +0.000179 | 0.002739 |
| tsm_seed2 | all | 0.787695 | 0.787693 | 0.787706 | 0.787691 | -0.000003 | 0.000015 |
| tsm_seed2 | gopro_fisheye | 0.466347 | 0.466347 | 0.466347 | 0.466347 | +0.000000 | 0.000000 |
| tsm_seed2 | industrial | 0.971174 | 0.971174 | 0.971174 | 0.971174 | +0.000000 | 0.000000 |
| tsm_seed2 | meadow | 0.650867 | 0.650852 | 0.650877 | 0.650850 | -0.000014 | 0.000027 |
| tsm_seed3 | all | 0.797465 | 0.797465 | 0.797465 | 0.797465 | -0.000000 | 0.000000 |
| tsm_seed3 | gopro_fisheye | 0.466325 | 0.466325 | 0.466325 | 0.466325 | +0.000000 | 0.000000 |
| tsm_seed3 | industrial | 0.976277 | 0.976277 | 0.976277 | 0.976277 | +0.000000 | 0.000000 |
| tsm_seed3 | meadow | 0.672029 | 0.672029 | 0.672029 | 0.672029 | +0.000000 | 0.000000 |
| r3d_18_seed1 | all | 0.799956 | 0.799954 | 0.799958 | 0.799954 | -0.000002 | 0.000005 |
| r3d_18_seed1 | gopro_fisheye | 0.465803 | 0.465803 | 0.465803 | 0.465803 | +0.000000 | 0.000000 |
| r3d_18_seed1 | industrial | 0.949623 | 0.949622 | 0.949626 | 0.949622 | -0.000001 | 0.000004 |
| r3d_18_seed1 | meadow | 0.751335 | 0.751335 | 0.751342 | 0.751335 | +0.000000 | 0.000007 |
| r3d_18_seed2 | all | 0.773377 | 0.773360 | 0.773605 | 0.772422 | -0.000017 | 0.001183 |
| r3d_18_seed2 | gopro_fisheye | 0.466331 | 0.466331 | 0.466331 | 0.466331 | -0.000000 | 0.000000 |
| r3d_18_seed2 | industrial | 0.909189 | 0.909177 | 0.909194 | 0.909176 | -0.000012 | 0.000019 |
| r3d_18_seed2 | meadow | 0.741889 | 0.741951 | 0.742586 | 0.739649 | +0.000063 | 0.002937 |
| r3d_18_seed3 | all | 0.799242 | 0.799241 | 0.799243 | 0.799240 | -0.000001 | 0.000003 |
| r3d_18_seed3 | gopro_fisheye | 0.466111 | 0.466111 | 0.466111 | 0.466111 | -0.000000 | 0.000000 |
| r3d_18_seed3 | industrial | 0.956219 | 0.956219 | 0.956220 | 0.956219 | +0.000000 | 0.000001 |
| r3d_18_seed3 | meadow | 0.741924 | 0.741923 | 0.741937 | 0.741922 | -0.000000 | 0.000015 |

**Val, training pass, scratch**

| run | scope | committed | grouped | ties positives first | ties negatives first | grouped minus committed | bound spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | all | 0.765140 | 0.765140 | 0.765140 | 0.765140 | +0.000000 | 0.000000 |
| 2d_single_seed1 | gopro_fisheye | 0.446997 | 0.446997 | 0.446997 | 0.446997 | -0.000000 | 0.000000 |
| 2d_single_seed1 | industrial | 0.972782 | 0.972782 | 0.972782 | 0.972782 | +0.000000 | 0.000000 |
| 2d_single_seed1 | meadow | 0.599611 | 0.599611 | 0.599611 | 0.599611 | +0.000000 | 0.000000 |
| 2d_single_seed2 | all | 0.770737 | 0.770737 | 0.770737 | 0.770737 | -0.000000 | 0.000000 |
| 2d_single_seed2 | gopro_fisheye | 0.397150 | 0.397150 | 0.397150 | 0.397150 | +0.000000 | 0.000000 |
| 2d_single_seed2 | industrial | 0.973806 | 0.973806 | 0.973806 | 0.973806 | +0.000000 | 0.000000 |
| 2d_single_seed2 | meadow | 0.620518 | 0.620518 | 0.620519 | 0.620518 | +0.000000 | 0.000001 |
| 2d_single_seed3 | all | 0.735674 | 0.735674 | 0.735674 | 0.735674 | -0.000000 | 0.000000 |
| 2d_single_seed3 | gopro_fisheye | 0.412636 | 0.412636 | 0.412636 | 0.412636 | +0.000000 | 0.000000 |
| 2d_single_seed3 | industrial | 0.974529 | 0.974529 | 0.974529 | 0.974529 | -0.000000 | 0.000000 |
| 2d_single_seed3 | meadow | 0.555447 | 0.555447 | 0.555447 | 0.555447 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed1 | all | 0.682576 | 0.682572 | 0.682576 | 0.682571 | -0.000005 | 0.000005 |
| 2d_tframe_logitavg_seed1 | gopro_fisheye | 0.341714 | 0.341716 | 0.341714 | 0.341714 | +0.000002 | 0.000000 |
| 2d_tframe_logitavg_seed1 | industrial | 0.973334 | 0.973334 | 0.973334 | 0.973334 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed1 | meadow | 0.400877 | 0.400850 | 0.400877 | 0.400848 | -0.000027 | 0.000029 |
| 2d_tframe_logitavg_seed2 | all | 0.713876 | 0.713589 | 0.713885 | 0.712612 | -0.000287 | 0.001273 |
| 2d_tframe_logitavg_seed2 | gopro_fisheye | 0.296324 | 0.296401 | 0.296393 | 0.296319 | +0.000077 | 0.000074 |
| 2d_tframe_logitavg_seed2 | industrial | 0.974110 | 0.974110 | 0.974117 | 0.974110 | +0.000000 | 0.000007 |
| 2d_tframe_logitavg_seed2 | meadow | 0.460713 | 0.460422 | 0.461062 | 0.459754 | -0.000291 | 0.001307 |
| 2d_tframe_logitavg_seed3 | all | 0.688603 | 0.687690 | 0.688627 | 0.685110 | -0.000913 | 0.003517 |
| 2d_tframe_logitavg_seed3 | gopro_fisheye | 0.264594 | 0.265664 | 0.267639 | 0.264594 | +0.001070 | 0.003045 |
| 2d_tframe_logitavg_seed3 | industrial | 0.975445 | 0.975445 | 0.975448 | 0.975445 | +0.000000 | 0.000003 |
| 2d_tframe_logitavg_seed3 | meadow | 0.378849 | 0.377829 | 0.379500 | 0.375694 | -0.001020 | 0.003806 |
| tsm_seed1 | all | 0.795371 | 0.795364 | 0.795372 | 0.795364 | -0.000007 | 0.000009 |
| tsm_seed1 | gopro_fisheye | 0.414961 | 0.414962 | 0.414961 | 0.414961 | +0.000002 | 0.000000 |
| tsm_seed1 | industrial | 0.977506 | 0.977506 | 0.977507 | 0.977506 | +0.000000 | 0.000000 |
| tsm_seed1 | meadow | 0.685488 | 0.685469 | 0.685499 | 0.685466 | -0.000019 | 0.000034 |
| tsm_seed2 | all | 0.790333 | 0.790333 | 0.790333 | 0.790333 | -0.000000 | 0.000000 |
| tsm_seed2 | gopro_fisheye | 0.447318 | 0.447318 | 0.447318 | 0.447318 | -0.000000 | 0.000000 |
| tsm_seed2 | industrial | 0.977541 | 0.977541 | 0.977541 | 0.977541 | -0.000000 | 0.000000 |
| tsm_seed2 | meadow | 0.665537 | 0.665537 | 0.665537 | 0.665537 | +0.000000 | 0.000000 |
| tsm_seed3 | all | 0.786538 | 0.786537 | 0.786538 | 0.786537 | -0.000001 | 0.000001 |
| tsm_seed3 | gopro_fisheye | 0.431942 | 0.431942 | 0.431942 | 0.431942 | +0.000000 | 0.000000 |
| tsm_seed3 | industrial | 0.977160 | 0.977160 | 0.977160 | 0.977160 | +0.000000 | 0.000000 |
| tsm_seed3 | meadow | 0.646279 | 0.646276 | 0.646284 | 0.646274 | -0.000003 | 0.000010 |
| r3d_18_seed1 | all | 0.803988 | 0.803559 | 0.803993 | 0.802219 | -0.000428 | 0.001774 |
| r3d_18_seed1 | gopro_fisheye | 0.450729 | 0.450786 | 0.450729 | 0.450729 | +0.000057 | 0.000000 |
| r3d_18_seed1 | industrial | 0.975735 | 0.975735 | 0.975735 | 0.975735 | +0.000000 | 0.000000 |
| r3d_18_seed1 | meadow | 0.686337 | 0.686471 | 0.686509 | 0.685922 | +0.000134 | 0.000587 |
| r3d_18_seed2 | all | 0.789532 | 0.788466 | 0.789710 | 0.784451 | -0.001066 | 0.005259 |
| r3d_18_seed2 | gopro_fisheye | 0.450932 | 0.450292 | 0.450932 | 0.448951 | -0.000640 | 0.001981 |
| r3d_18_seed2 | industrial | 0.970264 | 0.970262 | 0.970265 | 0.970262 | -0.000002 | 0.000002 |
| r3d_18_seed2 | meadow | 0.665666 | 0.665750 | 0.668946 | 0.660104 | +0.000085 | 0.008842 |
| r3d_18_seed3 | all | 0.785289 | 0.784832 | 0.785474 | 0.782343 | -0.000457 | 0.003131 |
| r3d_18_seed3 | gopro_fisheye | 0.439777 | 0.439600 | 0.439777 | 0.439581 | -0.000177 | 0.000196 |
| r3d_18_seed3 | industrial | 0.975226 | 0.975087 | 0.975457 | 0.973125 | -0.000140 | 0.002332 |
| r3d_18_seed3 | meadow | 0.650109 | 0.650049 | 0.650833 | 0.648193 | -0.000060 | 0.002640 |

**Val, final pass, pretrained**

| run | scope | committed | grouped | ties positives first | ties negatives first | grouped minus committed | bound spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | all | 0.716043 | 0.716041 | 0.716053 | 0.716040 | -0.000003 | 0.000013 |
| 2d_single_seed1 | gopro_fisheye | 0.465262 | 0.465262 | 0.465262 | 0.465262 | +0.000000 | 0.000000 |
| 2d_single_seed1 | industrial | 0.941703 | 0.941713 | 0.941709 | 0.941703 | +0.000010 | 0.000006 |
| 2d_single_seed1 | meadow | 0.545062 | 0.545062 | 0.545075 | 0.545060 | -0.000001 | 0.000014 |
| 2d_single_seed2 | all | 0.770826 | 0.770826 | 0.770826 | 0.770826 | +0.000000 | 0.000000 |
| 2d_single_seed2 | gopro_fisheye | 0.463620 | 0.463620 | 0.463620 | 0.463620 | -0.000000 | 0.000000 |
| 2d_single_seed2 | industrial | 0.965782 | 0.965782 | 0.965782 | 0.965782 | +0.000000 | 0.000000 |
| 2d_single_seed2 | meadow | 0.666540 | 0.666540 | 0.666540 | 0.666540 | +0.000000 | 0.000000 |
| 2d_single_seed3 | all | 0.732298 | 0.732297 | 0.732300 | 0.732297 | -0.000001 | 0.000003 |
| 2d_single_seed3 | gopro_fisheye | 0.465798 | 0.465798 | 0.465798 | 0.465798 | +0.000000 | 0.000000 |
| 2d_single_seed3 | industrial | 0.956929 | 0.956930 | 0.956930 | 0.956929 | +0.000001 | 0.000001 |
| 2d_single_seed3 | meadow | 0.574322 | 0.574320 | 0.574328 | 0.574319 | -0.000003 | 0.000009 |
| 2d_tframe_logitavg_seed1 | all | 0.702723 | 0.682704 | 0.716574 | 0.627915 | -0.020019 | 0.088659 |
| 2d_tframe_logitavg_seed1 | gopro_fisheye | 0.464563 | 0.462107 | 0.464587 | 0.452251 | -0.002456 | 0.012336 |
| 2d_tframe_logitavg_seed1 | industrial | 0.973427 | 0.973421 | 0.973446 | 0.973419 | -0.000006 | 0.000026 |
| 2d_tframe_logitavg_seed1 | meadow | 0.475025 | 0.458032 | 0.534083 | 0.388507 | -0.016992 | 0.145577 |
| 2d_tframe_logitavg_seed2 | all | 0.768320 | 0.768316 | 0.768346 | 0.768310 | -0.000004 | 0.000036 |
| 2d_tframe_logitavg_seed2 | gopro_fisheye | 0.466006 | 0.466006 | 0.466006 | 0.466006 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed2 | industrial | 0.975638 | 0.975638 | 0.975638 | 0.975638 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed2 | meadow | 0.568477 | 0.568472 | 0.568593 | 0.568439 | -0.000005 | 0.000154 |
| 2d_tframe_logitavg_seed3 | all | 0.751001 | 0.750994 | 0.751011 | 0.750992 | -0.000007 | 0.000018 |
| 2d_tframe_logitavg_seed3 | gopro_fisheye | 0.465605 | 0.465605 | 0.465605 | 0.465605 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed3 | industrial | 0.977387 | 0.977387 | 0.977387 | 0.977387 | -0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed3 | meadow | 0.498594 | 0.498574 | 0.498644 | 0.498567 | -0.000020 | 0.000077 |
| tsm_seed1 | all | 0.753278 | 0.753310 | 0.753514 | 0.752356 | +0.000032 | 0.001158 |
| tsm_seed1 | gopro_fisheye | 0.466401 | 0.466401 | 0.466401 | 0.466401 | +0.000000 | 0.000000 |
| tsm_seed1 | industrial | 0.959899 | 0.959898 | 0.959901 | 0.959898 | -0.000001 | 0.000003 |
| tsm_seed1 | meadow | 0.597452 | 0.597631 | 0.598171 | 0.595433 | +0.000179 | 0.002739 |
| tsm_seed2 | all | 0.787695 | 0.787693 | 0.787706 | 0.787691 | -0.000003 | 0.000015 |
| tsm_seed2 | gopro_fisheye | 0.466347 | 0.466347 | 0.466347 | 0.466347 | +0.000000 | 0.000000 |
| tsm_seed2 | industrial | 0.971174 | 0.971174 | 0.971174 | 0.971174 | +0.000000 | 0.000000 |
| tsm_seed2 | meadow | 0.650867 | 0.650852 | 0.650877 | 0.650850 | -0.000014 | 0.000027 |
| tsm_seed3 | all | 0.797465 | 0.797465 | 0.797465 | 0.797465 | -0.000000 | 0.000000 |
| tsm_seed3 | gopro_fisheye | 0.466325 | 0.466325 | 0.466325 | 0.466325 | +0.000000 | 0.000000 |
| tsm_seed3 | industrial | 0.976277 | 0.976277 | 0.976277 | 0.976277 | +0.000000 | 0.000000 |
| tsm_seed3 | meadow | 0.672029 | 0.672029 | 0.672029 | 0.672029 | +0.000000 | 0.000000 |
| r3d_18_seed1 | all | 0.799956 | 0.799954 | 0.799958 | 0.799954 | -0.000002 | 0.000005 |
| r3d_18_seed1 | gopro_fisheye | 0.465803 | 0.465803 | 0.465803 | 0.465803 | +0.000000 | 0.000000 |
| r3d_18_seed1 | industrial | 0.949623 | 0.949622 | 0.949626 | 0.949622 | -0.000001 | 0.000004 |
| r3d_18_seed1 | meadow | 0.751335 | 0.751335 | 0.751342 | 0.751335 | +0.000000 | 0.000007 |
| r3d_18_seed2 | all | 0.773377 | 0.773360 | 0.773605 | 0.772422 | -0.000017 | 0.001183 |
| r3d_18_seed2 | gopro_fisheye | 0.466331 | 0.466331 | 0.466331 | 0.466331 | -0.000000 | 0.000000 |
| r3d_18_seed2 | industrial | 0.909189 | 0.909177 | 0.909194 | 0.909176 | -0.000012 | 0.000019 |
| r3d_18_seed2 | meadow | 0.741889 | 0.741951 | 0.742586 | 0.739649 | +0.000063 | 0.002937 |
| r3d_18_seed3 | all | 0.799242 | 0.799241 | 0.799243 | 0.799240 | -0.000001 | 0.000003 |
| r3d_18_seed3 | gopro_fisheye | 0.466111 | 0.466111 | 0.466111 | 0.466111 | -0.000000 | 0.000000 |
| r3d_18_seed3 | industrial | 0.956219 | 0.956219 | 0.956220 | 0.956219 | +0.000000 | 0.000001 |
| r3d_18_seed3 | meadow | 0.741924 | 0.741923 | 0.741937 | 0.741922 | -0.000000 | 0.000015 |

**Test, final pass, pretrained**

| run | scope | committed | grouped | ties positives first | ties negatives first | grouped minus committed | bound spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | all | 0.732332 | 0.732331 | 0.732332 | 0.732331 | -0.000001 | 0.000001 |
| 2d_single_seed1 | gopro_fisheye | 0.934391 | 0.934391 | 0.934391 | 0.934391 | +0.000000 | 0.000000 |
| 2d_single_seed1 | industrial | 0.627890 | 0.627889 | 0.627890 | 0.627889 | -0.000001 | 0.000001 |
| 2d_single_seed1 | meadow | 0.900687 | 0.900685 | 0.900688 | 0.900685 | -0.000002 | 0.000003 |
| 2d_single_seed2 | all | 0.763830 | 0.763830 | 0.763830 | 0.763830 | -0.000000 | 0.000000 |
| 2d_single_seed2 | gopro_fisheye | 0.934300 | 0.934300 | 0.934300 | 0.934300 | +0.000000 | 0.000000 |
| 2d_single_seed2 | industrial | 0.674310 | 0.674310 | 0.674310 | 0.674310 | +0.000000 | 0.000000 |
| 2d_single_seed2 | meadow | 0.904281 | 0.904281 | 0.904281 | 0.904281 | +0.000000 | 0.000000 |
| 2d_single_seed3 | all | 0.772082 | 0.772081 | 0.772083 | 0.772081 | -0.000000 | 0.000001 |
| 2d_single_seed3 | gopro_fisheye | 0.934381 | 0.934381 | 0.934381 | 0.934381 | +0.000000 | 0.000000 |
| 2d_single_seed3 | industrial | 0.694532 | 0.694532 | 0.694532 | 0.694532 | -0.000000 | 0.000001 |
| 2d_single_seed3 | meadow | 0.899278 | 0.899275 | 0.899279 | 0.899274 | -0.000003 | 0.000005 |
| 2d_tframe_logitavg_seed1 | all | 0.643642 | 0.636090 | 0.684792 | 0.557527 | -0.007552 | 0.127264 |
| 2d_tframe_logitavg_seed1 | gopro_fisheye | 0.934426 | 0.934426 | 0.934426 | 0.934426 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed1 | industrial | 0.543735 | 0.507876 | 0.564431 | 0.434610 | -0.035859 | 0.129821 |
| 2d_tframe_logitavg_seed1 | meadow | 0.864236 | 0.842800 | 0.882401 | 0.761367 | -0.021437 | 0.121034 |
| 2d_tframe_logitavg_seed2 | all | 0.714430 | 0.714426 | 0.714451 | 0.714424 | -0.000004 | 0.000026 |
| 2d_tframe_logitavg_seed2 | gopro_fisheye | 0.934421 | 0.934421 | 0.934421 | 0.934421 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed2 | industrial | 0.612632 | 0.612620 | 0.612657 | 0.612617 | -0.000012 | 0.000040 |
| 2d_tframe_logitavg_seed2 | meadow | 0.883832 | 0.883832 | 0.883833 | 0.883832 | +0.000000 | 0.000001 |
| 2d_tframe_logitavg_seed3 | all | 0.709394 | 0.709390 | 0.709402 | 0.709390 | -0.000004 | 0.000012 |
| 2d_tframe_logitavg_seed3 | gopro_fisheye | 0.934419 | 0.934419 | 0.934419 | 0.934419 | +0.000000 | 0.000000 |
| 2d_tframe_logitavg_seed3 | industrial | 0.604173 | 0.604166 | 0.604184 | 0.604165 | -0.000007 | 0.000019 |
| 2d_tframe_logitavg_seed3 | meadow | 0.868356 | 0.868353 | 0.868359 | 0.868352 | -0.000004 | 0.000006 |
| tsm_seed1 | all | 0.709801 | 0.709801 | 0.709804 | 0.709801 | -0.000001 | 0.000003 |
| tsm_seed1 | gopro_fisheye | 0.934417 | 0.934417 | 0.934417 | 0.934417 | +0.000000 | 0.000000 |
| tsm_seed1 | industrial | 0.578551 | 0.578549 | 0.578554 | 0.578548 | -0.000002 | 0.000006 |
| tsm_seed1 | meadow | 0.911427 | 0.911427 | 0.911427 | 0.911427 | +0.000000 | 0.000000 |
| tsm_seed2 | all | 0.740529 | 0.740528 | 0.740532 | 0.740527 | -0.000002 | 0.000005 |
| tsm_seed2 | gopro_fisheye | 0.934426 | 0.934426 | 0.934426 | 0.934426 | +0.000000 | 0.000000 |
| tsm_seed2 | industrial | 0.632881 | 0.632877 | 0.632885 | 0.632876 | -0.000004 | 0.000009 |
| tsm_seed2 | meadow | 0.899531 | 0.899531 | 0.899536 | 0.899531 | +0.000000 | 0.000005 |
| tsm_seed3 | all | 0.759173 | 0.759173 | 0.759173 | 0.759173 | +0.000000 | 0.000000 |
| tsm_seed3 | gopro_fisheye | 0.934424 | 0.934424 | 0.934424 | 0.934424 | -0.000000 | 0.000000 |
| tsm_seed3 | industrial | 0.669373 | 0.669373 | 0.669373 | 0.669373 | +0.000000 | 0.000000 |
| tsm_seed3 | meadow | 0.894863 | 0.894863 | 0.894863 | 0.894863 | +0.000000 | 0.000001 |
| r3d_18_seed1 | all | 0.819320 | 0.819319 | 0.819320 | 0.819319 | -0.000000 | 0.000000 |
| r3d_18_seed1 | gopro_fisheye | 0.932246 | 0.932246 | 0.932246 | 0.932246 | +0.000000 | 0.000000 |
| r3d_18_seed1 | industrial | 0.764615 | 0.764615 | 0.764616 | 0.764615 | -0.000001 | 0.000001 |
| r3d_18_seed1 | meadow | 0.919980 | 0.919980 | 0.919980 | 0.919980 | +0.000000 | 0.000000 |
| r3d_18_seed2 | all | 0.806157 | 0.806152 | 0.806160 | 0.806152 | -0.000005 | 0.000008 |
| r3d_18_seed2 | gopro_fisheye | 0.934091 | 0.934091 | 0.934091 | 0.934091 | -0.000000 | 0.000000 |
| r3d_18_seed2 | industrial | 0.750395 | 0.750391 | 0.750395 | 0.750391 | -0.000003 | 0.000004 |
| r3d_18_seed2 | meadow | 0.918616 | 0.918616 | 0.918628 | 0.918616 | +0.000000 | 0.000012 |
| r3d_18_seed3 | all | 0.815527 | 0.815527 | 0.815528 | 0.815526 | -0.000001 | 0.000002 |
| r3d_18_seed3 | gopro_fisheye | 0.933987 | 0.933987 | 0.933987 | 0.933987 | +0.000000 | 0.000000 |
| r3d_18_seed3 | industrial | 0.766320 | 0.766320 | 0.766320 | 0.766320 | -0.000000 | 0.000000 |
| r3d_18_seed3 | meadow | 0.914230 | 0.914229 | 0.914231 | 0.914229 | -0.000001 | 0.000002 |

## 4. Threshold selection

**For all 12 runs, neither the selected threshold nor the reported precision,
recall, true-positive or false-positive counts depend on tie order. No run is
affected.**

The selection, `tools/evaluate_final.py:77-101`, ranks with the same stable
argsort and evaluates F1 at every rank, so a mid-tie rank could have been
chosen. It was re-run on each run's training-pass validation file under the
committed order, positives first, negatives first, and grouped (F1 at
distinct-score thresholds only, `grouped_max_f1`). All four return the same
threshold for every run. In every run the committed argmax rank equals the
number of proposals scoring at or above the threshold, so the selected point
is the end of its tie group and the reported validation precision and recall
are the values the whole tie gives. The only tie at a selected threshold is
in `2d_tframe_logitavg_seed1`, two positives and no negatives.

Downstream, `metrics.recall_at_score` (`src/metrics.py:125-139`) admits every
proposal with `score >= threshold`, so for a fixed threshold the reported TP,
FP, precision and recall on the final validation pass and on test do not
depend on order at all. With the threshold unchanged, they are identical
under all four treatments; the committed `at_threshold` values were
reproduced exactly for both.

| run | committed threshold | same threshold under all four | val positives at threshold | val negatives at threshold | committed rank | proposals at score >= threshold | rank falls inside a tie | reported val precision | val precision, whole tie | reported val recall | val recall, whole tie | val-final TP/FP identical | test TP/FP identical |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 0.9613165855 | yes | 1 | 0 | 4440 | 4440 | no | 0.796847 | 0.796847 | 0.674933 | 0.674933 | yes | yes |
| 2d_single_seed2 | 0.8545408845 | yes | 1 | 0 | 4467 | 4467 | no | 0.845310 | 0.845310 | 0.720336 | 0.720336 | yes | yes |
| 2d_single_seed3 | 0.9646634459 | yes | 1 | 0 | 4655 | 4655 | no | 0.785177 | 0.785177 | 0.697253 | 0.697253 | yes | yes |
| 2d_tframe_logitavg_seed1 | 0.9999147654 | yes | 2 | 0 | 4543 | 4543 | no | 0.767554 | 0.767554 | 0.665204 | 0.665204 | yes | yes |
| 2d_tframe_logitavg_seed2 | 0.8779022694 | yes | 1 | 0 | 4555 | 4555 | no | 0.841712 | 0.841712 | 0.731400 | 0.731400 | yes | yes |
| 2d_tframe_logitavg_seed3 | 0.9424409866 | yes | 1 | 0 | 4307 | 4307 | no | 0.840260 | 0.840260 | 0.690385 | 0.690385 | yes | yes |
| tsm_seed1 | 0.6116742492 | yes | 1 | 0 | 4310 | 4310 | no | 0.862645 | 0.862645 | 0.709271 | 0.709271 | yes | yes |
| tsm_seed2 | 0.9589767456 | yes | 1 | 0 | 4080 | 4080 | no | 0.923039 | 0.923039 | 0.718428 | 0.718428 | yes | yes |
| tsm_seed3 | 0.8015173078 | yes | 1 | 0 | 4076 | 4076 | no | 0.948234 | 0.948234 | 0.737314 | 0.737314 | yes | yes |
| r3d_18_seed1 | 0.7008087635 | yes | 1 | 0 | 4418 | 4418 | no | 0.896333 | 0.896333 | 0.755437 | 0.755437 | yes | yes |
| r3d_18_seed2 | 0.9823421836 | yes | 1 | 0 | 4558 | 4558 | no | 0.837429 | 0.837429 | 0.728157 | 0.728157 | yes | yes |
| r3d_18_seed3 | 0.6912561059 | yes | 1 | 0 | 4438 | 4438 | no | 0.906039 | 0.906039 | 0.767074 | 0.767074 | yes | yes |

## 5. Early stopping

**Yes.** The per-epoch subset AP that drove early stopping and checkpoint
selection went through the same function, `metrics.average_precision`, at
`tools/train_arm.py:215-216`, on scores from `streaming_eval.evaluate`, so
ties were ordered by evaluation order in the same way. The selection rule is
`if ap > best_ap` (`tools/train_arm.py:220`).

**Unavailable: whether any early-stopping or checkpoint decision depends on
tie order.** The per-epoch subset scores were not saved; only the subset AP
in each `epochs.csv` survives, so the subset AP cannot be recomputed under
other tie treatments from existing files.
