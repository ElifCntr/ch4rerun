# Validation scene diagnostics: meadow, fisheye, industrial

28 November 2026. Validation only. No test file was opened, no video was
decoded, no annotation file was read, and nothing was trained.

Reproduce with `python tools/val_scene_diagnostic.py`. It asserts every
recomputed figure against its committed counterpart (per-run and per-scene AP
and `n_scored` against `reports/val_final_results.json`, per-video positive,
negative and ignored counts against `reports/extraction_stats.csv`, the
negative draw table against `data/negatives/negatives_meta.json`, and the
fisheye matched and evaluated box counts) and exits non-zero with a diff on
any mismatch. All passed. Artefacts:

- `reports/val_scene_diagnostic.log`, every table below as generated
- `reports/val_scene_diagnostic_b2.csv`, B2 per run, scene and video
- `reports/val_scene_diagnostic_b3.csv`, B3 per run and scene, ten bands
- `reports/val_scene_diagnostic_c.csv`, C breakdowns

Inputs: `reports/val_final_scores.npz` (written by the 26 August val pass of
`tools/evaluate_final.py` at each run's selected checkpoint, `best.pt`;
existing, not committed, `*.npz` being ignored), plus the committed files named
above, `reports/stratification_band_edges.txt`, `reports/negative_draw.txt`,
`reports/instances_boxes.csv` and `reports/item_d_stationarity_tracks.csv`.

`data/proposals/proposals.csv` was **not opened**, because it carries test
rows. One item below is unavailable for that reason and is marked as such.

## A. Protocol

### A1. A ground-truth box with no proposal at coverage >= 0.5

It counts in the denominator of recall and of average precision and
contributes no true positive. It cannot be recovered at any threshold.

The denominator is every ground-truth box at an evaluated centre, counted from
the annotation files independently of the proposals,
`tools/evaluate_final.py:287-288`:

    n_gt, n_gt_scene = count_ground_truth(frames_gt, videos, decoded,
                                          None, scene_of)

and passed as `n_gt_boxes` to the metric, `tools/evaluate_final.py:301-302`:

    ap_val, _, _, n_scored, n_ign = metrics.average_precision(
        sc, shared["labels"], n_gt, shared["gt_key"])

Inside the metric only scored proposals form the ranking, so an unproposed box
never appears in it, but recall divides by the full count,
`src/metrics.py:73-79`:

    order = np.argsort(-s, kind="stable")
    hit = (lab[order] == POSITIVE).astype(np.float64)
    tp = np.cumsum(hit)
    fp = np.cumsum(1.0 - hit)

    recall = tp / float(n_gt_boxes)
    precision = tp / np.maximum(tp + fp, 1e-12)

Average precision accumulates precision only over recall increments,
`src/metrics.py:84-87`:

    for p, r in zip(precision, recall):
        if r > prev_r:
            ap += p * (r - prev_r)
            prev_r = r

so recall tops out at matched boxes over all boxes and the area between that
point and recall 1 contributes zero. That maximum is the proposal ceiling,
`src/metrics.py:94`:

    return float((labels == POSITIVE).sum()) / float(n_gt_boxes)

The same denominator governs recall at the operating threshold,
`src/metrics.py:136`:

    "recall": tp / float(n_gt_boxes),

and threshold selection, `tools/evaluate_final.py:94`:

    recall = tp / float(n_gt_boxes)

Per scene, `metrics.by_group` is passed `n_gt_scene` from the same count
(`tools/evaluate_final.py:303-304`), so the scene ceiling and AP carry the
scene's unproposed boxes in the same way.

### A2. Which ground-truth boxes are excluded

Exactly the boxes on the first 3 and the last 4 decoded frames of each video,
and no others. The rule is the frame range at `src/streaming_eval.py:176`:

    for f in range(LEAD, n - TRAIL):

with `LEAD = 3` and `TRAIL = 4` from `T = 8` (`src/streaming_eval.py:41-43`),
and `n` the decoded frame count read from `reports/extraction_stats.csv`
(`tools/evaluate_final.py:280`). These frames cannot be the centre of a full
T = 8 window. No box is excluded for size, position, edge clipping, scene or
any proposal property. The full derivation, with assertions, is committed at
`reports/window_exclusions.md`; the figures below are from
`reports/window_exclusions.csv`.

Test, 6,905 split boxes, 28 excluded, 6,877 evaluated:

| scene | split basis | evaluated basis | excluded |
| --- | ---: | ---: | ---: |
| industrial | 4,660 | 4,642 | 18 |
| meadow | 1,571 | 1,564 | 7 |
| gopro_fisheye | 674 | 671 | 3 |
| **total** | **6,905** | **6,877** | **28** |

Validation, 5,259 split boxes, 17 excluded, 5,242 evaluated:

| scene | split basis | evaluated basis | excluded |
| --- | ---: | ---: | ---: |
| industrial | 2,524 | 2,517 | 7 |
| meadow | 1,925 | 1,921 | 4 |
| gopro_fisheye | 810 | 804 | 6 |
| **total** | **5,259** | **5,242** | **17** |

The evaluated-basis figures equal the `n_gt_by_scene` values in
`reports/test_final_results.json` and `reports/val_final_results.json`
exactly. Per video, from `reports/window_exclusions.csv`: test industrial
7 + 4 + 7, meadow 3 + 0 + 4, fisheye 3 (`gopro_004`); validation industrial 7,
meadow 4 + 0 + 0 + 0 (all four in `GOPR5843_002`), fisheye 6 (`gopro_005`,
frames 0, 1, 2, 807, 808, 809). The validation split is confirmed at frame
level against `reports/instances_boxes.csv`; the test split rests on the
committed `gt_boxes_in_valid_window` column, since no committed artefact
carries per-frame test boxes. This was not re-derived here, as doing so would
require opening test annotations.

### A3. Proposals with 0 < coverage < 0.5

They are labelled `ignored` at extraction and dropped before ranking. They are
neither true positives nor false positives, so they move neither precision nor
recall, and they were never trained as background.

Labelling, `tools/extract_proposals.py:292-300`:

    if k in pairs:
        label, gi = "positive", pairs[k]
    ...
    elif best[k] <= neg_cov:
        label, gi, c = "negative", -1, float(best[k])
    ...
    else:
        label, gi, c = "ignored", -1, float(best[k])

with `neg_cov = 0.0` and `pos_cov = 0.5` (`configs/ch4.yaml:114-115`) and
`best` the proposal's highest coverage over all boxes in the frame. Removal
before ranking, `src/metrics.py:58-60`:

    keep = labels != IGNORED
    n_ignored = int((~keep).sum())
    s, lab = scores[keep], labels[keep]

and likewise at `tools/evaluate_final.py:84` for threshold selection and
`src/metrics.py:130` for the operating point.

Two qualifications follow from the code.

1. `ignored` is wider than the open band. A proposal with coverage >= 0.5 that
   loses the greedy one-to-one assignment (`tools/extract_proposals.py:119-123`)
   is also `ignored`, because it is not in `pairs` and its best coverage is
   above 0. On validation every frame carries at most one box (checked against
   `reports/instances_boxes.csv`), so such a proposal is a second blob covering
   the same drone.
2. A blob outside the area limits is removed before coverage is computed
   (`tools/extract_proposals.py:284`) and is not a proposal under any label.

Validation ignored counts, from `reports/extraction_stats.csv` and equal to
`n_ignored` in `reports/val_final_results.json`: meadow 402, fisheye 278,
industrial 37, total 717.

**Unavailable:** the split of those 717 into 0 < coverage < 0.5 and
coverage >= 0.5 unassigned. It needs the `coverage` column of
`data/proposals/proposals.csv`, which was not opened because it contains test
rows. A read filtered to `split == val` would answer it.

## B. Validation meadow, fisheye, industrial

### B1. Background proposals per frame and per matched drone

Background is label `negative`, coverage exactly 0. Frames are evaluated
centres. Source `reports/extraction_stats.csv`.

| scene | video | evaluated centres | background | per frame | matched drones | per matched drone | ignored |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| meadow | GOPR5843_002 | 417 | 41,290 | 99.0 | 118 | 349.9 | 261 |
| meadow | GOPR5843_005 | 564 | 101,182 | 179.4 | 480 | 210.8 | 51 |
| meadow | GOPR5846_002 | 679 | 92,211 | 135.8 | 580 | 159.0 | 80 |
| meadow | GOPR5846_005 | 443 | 22,378 | 50.5 | 369 | 60.6 | 10 |
| **meadow** | all | 2,103 | 257,061 | 122.2 | 1,547 | 166.2 | 402 |
| **gopro_fisheye** | gopro_005 | 804 | 417,384 | 519.1 | 375 | 1,113.0 | 278 |
| **industrial** | 2019_11_14_C0001_3922_matrice | 2,594 | 33,379 | 12.9 | 2,462 | 13.6 | 37 |

### B2. False positives scoring above the median true-positive score

Per run at its selected checkpoint, the median is taken over that scene's
positive proposals, and a false positive is a negative scoring strictly above
it. Scores saturate at exactly 1.0 in some runs: where the median is itself
1.0 a strict count is zero by construction, so the count at or above the
median and the number of positives scoring exactly 1.0 are given beside it.
Medians to ten decimal places; full precision in
`reports/val_scene_diagnostic_b2.csv`.

Arms are numbered in `ARMS` order of `tools/evaluate_final.py:62`: Arm 1
`2d_single`, Arm 2 `2d_tframe_logitavg`, Arm 3 `tsm`, Arm 4 `r3d_18`.

**Meadow**, by video:

| run | median TP score | TPs at 1.0 | GOPR5843_002 | GOPR5843_005 | GOPR5846_002 | GOPR5846_005 | total > | total >= |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 0.9986723661 | 30 | 106 | 48 | 3 | 4 | 161 | 161 |
| 2d_single_seed2 | 0.9967234731 | 0 | 7 | 3 | 2 | 0 | 12 | 12 |
| 2d_single_seed3 | 0.9978349805 | 0 | 78 | 27 | 2 | 2 | 109 | 109 |
| 2d_tframe_logitavg_seed1 | 0.9999990463 | 644 | 20 | 266 | 92 | 0 | 378 | 387 |
| 2d_tframe_logitavg_seed2 | 0.9870692492 | 44 | 2 | 330 | 23 | 2 | 357 | 357 |
| 2d_tframe_logitavg_seed3 | 0.9736297727 | 71 | 12 | 448 | 40 | 6 | 506 | 506 |
| tsm_seed1 | 0.9980186224 | 277 | 66 | 15 | 1 | 0 | 82 | 82 |
| tsm_seed2 | 0.9978476763 | 46 | 8 | 4 | 1 | 0 | 13 | 13 |
| tsm_seed3 | 0.9855344296 | 4 | 6 | 6 | 0 | 0 | 12 | 12 |
| r3d_18_seed1 | 0.9992115498 | 4 | 2 | 8 | 0 | 0 | 10 | 10 |
| r3d_18_seed2 | 0.9999879599 | 319 | 4 | 6 | 0 | 0 | 10 | 10 |
| r3d_18_seed3 | 0.9990314245 | 7 | 4 | 9 | 0 | 0 | 13 | 13 |

**Fisheye**, `gopro_005`, the only fisheye validation video:

| run | median TP score | TPs at 1.0 | > median | >= median |
| --- | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 0.9999989271 | 49 | 0 | 0 |
| 2d_single_seed2 | 0.9998667240 | 0 | 0 | 0 |
| 2d_single_seed3 | 0.9999871254 | 0 | 0 | 0 |
| 2d_tframe_logitavg_seed1 | 1.0000000000 | 355 | 0 | 2 |
| 2d_tframe_logitavg_seed2 | 0.9999997616 | 122 | 0 | 0 |
| 2d_tframe_logitavg_seed3 | 0.9999997616 | 140 | 0 | 0 |
| tsm_seed1 | 1.0000000000 | 215 | 0 | 0 |
| tsm_seed2 | 0.9999946356 | 0 | 0 | 0 |
| tsm_seed3 | 0.9999840260 | 0 | 0 | 0 |
| r3d_18_seed1 | 0.9998226762 | 49 | 0 | 0 |
| r3d_18_seed2 | 0.9999991655 | 100 | 0 | 0 |
| r3d_18_seed3 | 0.9995363951 | 48 | 0 | 0 |

**Industrial**, `2019_11_14_C0001_3922_matrice`, the only industrial validation
video:

| run | median TP score | TPs at 1.0 | > median | >= median |
| --- | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 0.9978716373 | 0 | 42 | 42 |
| 2d_single_seed2 | 0.9928742647 | 0 | 10 | 10 |
| 2d_single_seed3 | 0.9969560504 | 0 | 24 | 24 |
| 2d_tframe_logitavg_seed1 | 0.9999997616 | 986 | 0 | 0 |
| 2d_tframe_logitavg_seed2 | 0.9998719692 | 0 | 0 | 0 |
| 2d_tframe_logitavg_seed3 | 0.9999017715 | 3 | 0 | 0 |
| tsm_seed1 | 0.9978895783 | 107 | 20 | 20 |
| tsm_seed2 | 0.9980445802 | 0 | 5 | 5 |
| tsm_seed3 | 0.9958531857 | 0 | 0 | 0 |
| r3d_18_seed1 | 0.9998244643 | 5 | 11 | 11 |
| r3d_18_seed2 | 0.9997475147 | 78 | 43 | 43 |
| r3d_18_seed3 | 0.9996041656 | 12 | 15 | 15 |

### B3 and B4. Normalised-area distribution against the training shortfall

B3 bins the false positives of B2 (strictly above the median) and the scene's
matched drones on the ten stratification bands of
`reports/stratification_band_edges.txt`, by
`np.digitize(area_frac, inner, right=False)`, the expression of
`tools/draw_negatives.py:109-112`. For a matched drone the binned quantity is
the area fraction of the proposal that matched it, which is the quantity the
draw binned for positives. Band 0 is below 1.6155e-05 and band 9 is at or
above 7.53279e-04.

B4 is the training draw for the same scene and band from
`reports/negative_draw.txt`: quota, drawn and shortfall. The training videos
are not the validation videos, so B4 has no per-video breakdown.

**Meadow**

| | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 147 | 8 | 3 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 161 |
| 2d_single_seed2 | 9 | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 12 |
| 2d_single_seed3 | 98 | 3 | 5 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 109 |
| 2d_tframe_logitavg_seed1 | 205 | 76 | 59 | 12 | 9 | 14 | 0 | 3 | 0 | 0 | 378 |
| 2d_tframe_logitavg_seed2 | 110 | 141 | 61 | 14 | 11 | 20 | 0 | 0 | 0 | 0 | 357 |
| 2d_tframe_logitavg_seed3 | 193 | 167 | 89 | 22 | 15 | 20 | 0 | 0 | 0 | 0 | 506 |
| tsm_seed1 | 75 | 3 | 1 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 82 |
| tsm_seed2 | 9 | 2 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 13 |
| tsm_seed3 | 7 | 2 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| r3d_18_seed1 | 6 | 0 | 0 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 10 |
| r3d_18_seed2 | 7 | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 10 |
| r3d_18_seed3 | 7 | 0 | 1 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 13 |
| **matched drones, val** | 7 | 25 | 163 | 450 | 175 | 270 | 142 | 132 | 115 | 68 | 1,547 |
| training quota | 38 | 388 | 352 | 588 | 776 | 520 | 400 | 624 | 646 | 294 | 4,626 |
| training drawn | 38 | 388 | 352 | 588 | 776 | 520 | 400 | 497 | 276 | 61 | 3,896 |
| **training shortfall** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 127 | 370 | 233 | 730 |

**Fisheye.** No run has a false positive above its median true-positive score,
so every band count is 0 for all twelve runs.

| | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| false positives, every run | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **matched drones, val** | 26 | 24 | 51 | 48 | 27 | 32 | 66 | 101 | 0 | 0 | 375 |
| training quota | 2,292 | 1,536 | 1,438 | 890 | 636 | 384 | 920 | 674 | 622 | 530 | 9,922 |
| training drawn | 2,292 | 1,536 | 1,438 | 890 | 636 | 384 | 920 | 674 | 622 | 530 | 9,922 |
| **training shortfall** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Industrial**

| | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 40 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 42 |
| 2d_single_seed2 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| 2d_single_seed3 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| 2d_tframe_logitavg_seed1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2d_tframe_logitavg_seed2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2d_tframe_logitavg_seed3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tsm_seed1 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| tsm_seed2 | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| tsm_seed3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| r3d_18_seed1 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| r3d_18_seed2 | 43 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 43 |
| r3d_18_seed3 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15 |
| **matched drones, val** | 81 | 139 | 173 | 117 | 145 | 276 | 322 | 446 | 763 | 0 | 2,462 |
| training quota | 242 | 280 | 338 | 600 | 814 | 1,062 | 580 | 484 | 154 | 648 | 5,202 |
| training drawn | 242 | 280 | 338 | 600 | 814 | 1,062 | 580 | 484 | 154 | 648 | 5,202 |
| **training shortfall** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### What B shows, stated as observation

- In all twelve runs, no fisheye negative scores above the median fisheye
  true-positive score. At or above it, 2 do, in the one run whose median is
  exactly 1.0.
- Of the 1,663 meadow false-positive counts summed across the twelve runs
  (one proposal can count in several runs), 3 lie in bands 7 to 9, all in
  `2d_tframe_logitavg_seed1` band 7. The meadow training shortfall, 730, lies
  entirely in bands 7 to 9. Band 0 holds most of the meadow false positives
  in every run except `2d_tframe_logitavg_seed2`, whose largest band is 1; it
  holds 7 of the 1,547 matched meadow drones, and its training cell was filled
  in full (38 of 38).
- Every industrial false positive above the median lies in bands 0 to 3, and
  the industrial draw has no shortfall in any band.
- The meadow false positives of Arm 2 sit mainly in `GOPR5843_005` in all
  three seeds; those of Arms 1 and 3 sit mainly in `GOPR5843_002` where
  counts exceed 20.

Judgement, not a result: on these counts the training negative shortfall does
not coincide in band with the validation false positives that outrank the
median true positive, in any of the three scenes. Whether it bears on lower
ranks is not addressed here.

## C. Validation fisheye ceiling, proposal stage only

`gopro_005` has **811 decoded frames** (`reports/extraction_stats.csv`) and
evaluated centres 3 to 806. Of its 810 split boxes, 804 are evaluated (A2);
375 have a positive proposal at coverage >= 0.5 and **429 have none**, ceiling
0.4664. All 810 boxes belong to one track, track 0. Each frame carries at most
one box, so a box is matched exactly when its frame carries a positive in the
score file, which was asserted.

By frame index (the first bin starts at frame 3, the first evaluated centre):

| frames | evaluated boxes | matched | no proposal at 0.5 | share unmatched |
| --- | ---: | ---: | ---: | ---: |
| 0-24 | 22 | 0 | 22 | 1.000 |
| 25-49 | 25 | 0 | 25 | 1.000 |
| 50-74 | 25 | 0 | 25 | 1.000 |
| 75-99 | 25 | 0 | 25 | 1.000 |
| 100-124 | 25 | 2 | 23 | 0.920 |
| 125-149 | 25 | 1 | 24 | 0.960 |
| 150-810 | 657 | 372 | 285 | 0.434 |
| **total** | 804 | 375 | 429 | 0.534 |

By equivalent side, `sqrt(w * h)` in px as recorded in
`reports/instances_boxes.csv` (`tools/measure_instances.py:213`). Bins are
4 px wide, left-closed, chosen to span the observed range of 3.873 to
39.4208 px in ten equal bins:

| equivalent side, px | evaluated boxes | matched | no proposal at 0.5 | share unmatched |
| --- | ---: | ---: | ---: | ---: |
| 0-4 | 1 | 0 | 1 | 1.000 |
| 4-8 | 209 | 10 | 199 | 0.952 |
| 8-12 | 155 | 33 | 122 | 0.787 |
| 12-16 | 96 | 70 | 26 | 0.271 |
| 16-20 | 74 | 58 | 16 | 0.216 |
| 20-24 | 91 | 69 | 22 | 0.242 |
| 24-28 | 61 | 57 | 4 | 0.066 |
| 28-32 | 44 | 33 | 11 | 0.250 |
| 32-36 | 21 | 12 | 9 | 0.429 |
| 36-40 | 52 | 33 | 19 | 0.365 |
| **total** | 804 | 375 | 429 | 0.534 |

By stationarity. The committed measurement,
`reports/item_d_stationarity_tracks.csv` from `tools/measure_stationarity.py`,
records for each track only its **longest** run under each definition, so "in a
stationary run" here means in that longest run. Shorter runs are not recorded
and are unavailable without a new measurement.

Anchored definition (primary): track 0's longest run is 25 frames, frames 429
to 453.

| | evaluated boxes | matched | no proposal at 0.5 | share unmatched |
| --- | ---: | ---: | ---: | ---: |
| in run | 25 | 25 | 0 | 0.000 |
| outside run | 779 | 350 | 429 | 0.551 |

Pairwise definition (diagnostic): track 0's longest run is 765 frames, frames
45 to 809.

| | evaluated boxes | matched | no proposal at 0.5 | share unmatched |
| --- | ---: | ---: | ---: | ---: |
| in run | 762 | 375 | 387 | 0.508 |
| outside run | 42 | 0 | 42 | 1.000 |

Observations: 144 of the 147 evaluated boxes on frames 3 to 149 have no
proposal at 0.5, against 285 of 657 on frames 150 onwards. 322 of the 365
boxes with equivalent side below 12 px have none. None of the 429 unmatched
boxes lies in the anchored stationary run.

## D. Not run

D was not run, as the task specified. One premise of D was checked from
committed values: on meadow, seed 3 is the median-AP seed of both Arm 2
(0.4750, 0.5685, 0.4986 for seeds 1 to 3) and Arm 4 (0.7513345, 0.7418886,
0.7419236), from `reports/val_final_results.json`. Arm 4 seeds 2 and 3 differ
by 3.5e-05 in meadow AP, so its median seed is decided by that margin.

## Unavailable

- A3: the split of the 717 ignored validation proposals into coverage in
  (0, 0.5) and coverage >= 0.5 unassigned. Needs `data/proposals/proposals.csv`,
  which holds test rows and was not opened.
- A2: a frame-level derivation of the test exclusions. Needs test annotations.
- C: membership of stationary runs other than each track's longest. Not
  recorded by the committed measurement.
