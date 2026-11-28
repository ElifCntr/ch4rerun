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
- `reports/val_scene_diagnostic_b3.csv`, B3 per run and scene, ten bands,
  with matched drones and all background
- `reports/val_scene_diagnostic_b6.csv`, B6 ties and tie-ordered AP, full
  precision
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
| **background, val** | 192,261 | 32,774 | 19,131 | 6,908 | 2,497 | 2,125 | 979 | 351 | 35 | 0 | 257,061 |
| training quota | 38 | 388 | 352 | 588 | 776 | 520 | 400 | 624 | 646 | 294 | 4,626 |
| training drawn | 38 | 388 | 352 | 588 | 776 | 520 | 400 | 497 | 276 | 61 | 3,896 |
| **training shortfall** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 127 | 370 | 233 | 730 |

**Fisheye.** No run has a false positive above its median true-positive score,
so every band count is 0 for all twelve runs.

| | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| false positives, every run | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **matched drones, val** | 26 | 24 | 51 | 48 | 27 | 32 | 66 | 101 | 0 | 0 | 375 |
| **background, val** | 272,342 | 57,173 | 37,299 | 16,446 | 9,061 | 9,061 | 5,997 | 5,115 | 3,050 | 1,840 | 417,384 |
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
| **background, val** | 20,703 | 5,272 | 3,746 | 1,756 | 669 | 599 | 306 | 197 | 107 | 24 | 33,379 |
| training quota | 242 | 280 | 338 | 600 | 814 | 1,062 | 580 | 484 | 154 | 648 | 5,202 |
| training drawn | 242 | 280 | 338 | 600 | 814 | 1,062 | 580 | 484 | 154 | 648 | 5,202 |
| **training shortfall** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### B3 share. Per cent of each band's validation background above the median

Each cell is the false-positive count of B3 divided by the background count
of the same band and scene, times 100, to three decimal places. A dash marks a
band with no background. The total column is the scene's false positives over
its whole background. Fisheye is 0.000 in every cell of every run and is not
tabulated. Fisheye background bands 4 and 5 both hold 9,061 proposals; this
was checked and is a coincidence of counts over disjoint value ranges
(4.919e-05 to 6.2211e-05 and 6.2693e-05 to 8.8252e-05).

**Meadow**

| run | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 0.076 | 0.024 | 0.016 | 0.014 | 0.000 | 0.094 | 0.000 | 0.000 | 0.000 | - | 0.063 |
| 2d_single_seed2 | 0.005 | 0.000 | 0.000 | 0.014 | 0.000 | 0.094 | 0.000 | 0.000 | 0.000 | - | 0.005 |
| 2d_single_seed3 | 0.051 | 0.009 | 0.026 | 0.014 | 0.000 | 0.094 | 0.000 | 0.000 | 0.000 | - | 0.042 |
| 2d_tframe_logitavg_seed1 | 0.107 | 0.232 | 0.308 | 0.174 | 0.360 | 0.659 | 0.000 | 0.855 | 0.000 | - | 0.147 |
| 2d_tframe_logitavg_seed2 | 0.057 | 0.430 | 0.319 | 0.203 | 0.441 | 0.941 | 0.000 | 0.000 | 0.000 | - | 0.139 |
| 2d_tframe_logitavg_seed3 | 0.100 | 0.510 | 0.465 | 0.318 | 0.601 | 0.941 | 0.000 | 0.000 | 0.000 | - | 0.197 |
| tsm_seed1 | 0.039 | 0.009 | 0.005 | 0.014 | 0.000 | 0.094 | 0.000 | 0.000 | 0.000 | - | 0.032 |
| tsm_seed2 | 0.005 | 0.006 | 0.000 | 0.014 | 0.040 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.005 |
| tsm_seed3 | 0.004 | 0.006 | 0.010 | 0.014 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.005 |
| r3d_18_seed1 | 0.003 | 0.000 | 0.000 | 0.029 | 0.000 | 0.094 | 0.000 | 0.000 | 0.000 | - | 0.004 |
| r3d_18_seed2 | 0.004 | 0.000 | 0.000 | 0.014 | 0.000 | 0.094 | 0.000 | 0.000 | 0.000 | - | 0.004 |
| r3d_18_seed3 | 0.004 | 0.000 | 0.005 | 0.029 | 0.000 | 0.141 | 0.000 | 0.000 | 0.000 | - | 0.005 |

**Industrial**

| run | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | 0.193 | 0.019 | 0.000 | 0.057 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.126 |
| 2d_single_seed2 | 0.048 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.030 |
| 2d_single_seed3 | 0.116 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.072 |
| 2d_tframe_logitavg_seed1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2d_tframe_logitavg_seed2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2d_tframe_logitavg_seed3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| tsm_seed1 | 0.087 | 0.038 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.060 |
| tsm_seed2 | 0.019 | 0.000 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.015 |
| tsm_seed3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| r3d_18_seed1 | 0.053 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 |
| r3d_18_seed2 | 0.208 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.129 |
| r3d_18_seed3 | 0.072 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.045 |

### B5. Proposal ceiling per validation video

Evaluated boxes are `gt_boxes_in_valid_window` and matched boxes `gt_matched`
in `reports/extraction_stats.csv`. Matched equals the positive count in the
score file for every video, the evaluated sums equal `n_gt_by_scene`, and the
scene ceilings equal the committed per-scene ceilings; all asserted. Ceilings
to four decimal places.

| scene | video | evaluated boxes | matched | ceiling |
| --- | ---: | ---: | ---: | ---: |
| meadow | GOPR5843_002 | 389 | 118 | 0.3033 |
| meadow | GOPR5843_005 | 524 | 480 | 0.9160 |
| meadow | GOPR5846_002 | 629 | 580 | 0.9221 |
| meadow | GOPR5846_005 | 379 | 369 | 0.9736 |
| **meadow** | all | 1921 | 1547 | 0.8053 |
| gopro_fisheye | gopro_005 | 804 | 375 | 0.4664 |
| **gopro_fisheye** | all | 804 | 375 | 0.4664 |
| industrial | 2019_11_14_C0001_3922_matrice | 2517 | 2462 | 0.9781 |
| **industrial** | all | 2517 | 2462 | 0.9781 |

### B6. Ties at the maximum score, and AP under tie order

The softmax scores saturate, so distinct proposals share identical scores,
including exactly 1.0. The committed AP orders each tie by position in the
score file, under the stable sort at `src/metrics.py:73`. Here every tie in
the ranking, not only the tie at the maximum, is reordered positives first
(the upper bound over tie orders) and negatives first (the lower bound). The
committed AP lies inside those bounds in every row, which is asserted. "Mixed-
label tie groups" counts distinct score values held by at least one positive
and at least one negative, at any rank. The `all` row pools the three scenes,
so it also counts ties between proposals of different scenes and can exceed
the sum of the scene rows. AP to six decimal places; full precision in
`reports/val_scene_diagnostic_b6.csv`.

| run | scene | maximum score | positives at max | negatives at max | mixed-label tie groups, any score | negatives in them | committed AP | AP ties positives first | AP ties negatives first | spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2d_single_seed1 | meadow | 1.0000000000 | 30 | 0 | 10 | 11 | 0.545062 | 0.545075 | 0.545060 | 0.000014 |
| 2d_single_seed1 | gopro_fisheye | 1.0000000000 | 49 | 0 | 0 | 0 | 0.465262 | 0.465262 | 0.465262 | 0.000000 |
| 2d_single_seed1 | industrial | 0.9999996424 | 1 | 0 | 4 | 4 | 0.941703 | 0.941709 | 0.941703 | 0.000006 |
| 2d_single_seed1 | all | 1.0000000000 | 79 | 0 | 52 | 53 | 0.716043 | 0.716053 | 0.716040 | 0.000013 |
| 2d_single_seed2 | meadow | 0.9999989271 | 1 | 0 | 1 | 1 | 0.666540 | 0.666540 | 0.666540 | 0.000000 |
| 2d_single_seed2 | gopro_fisheye | 0.9999957085 | 1 | 0 | 0 | 0 | 0.463620 | 0.463620 | 0.463620 | 0.000000 |
| 2d_single_seed2 | industrial | 0.9999428988 | 1 | 0 | 0 | 0 | 0.965782 | 0.965782 | 0.965782 | 0.000000 |
| 2d_single_seed2 | all | 0.9999989271 | 1 | 0 | 4 | 4 | 0.770826 | 0.770826 | 0.770826 | 0.000000 |
| 2d_single_seed3 | meadow | 0.9999991655 | 1 | 0 | 5 | 5 | 0.574322 | 0.574328 | 0.574319 | 0.000009 |
| 2d_single_seed3 | gopro_fisheye | 0.9999996424 | 1 | 0 | 0 | 0 | 0.465798 | 0.465798 | 0.465798 | 0.000000 |
| 2d_single_seed3 | industrial | 0.9999750853 | 1 | 0 | 1 | 1 | 0.956929 | 0.956930 | 0.956929 | 0.000001 |
| 2d_single_seed3 | all | 0.9999996424 | 1 | 0 | 21 | 22 | 0.732298 | 0.732300 | 0.732297 | 0.000003 |
| 2d_tframe_logitavg_seed1 | meadow | 1.0000000000 | 644 | 182 | 121 | 637 | 0.475025 | 0.534083 | 0.388507 | 0.145577 |
| 2d_tframe_logitavg_seed1 | gopro_fisheye | 1.0000000000 | 355 | 2 | 3 | 4 | 0.464563 | 0.464587 | 0.452251 | 0.012336 |
| 2d_tframe_logitavg_seed1 | industrial | 1.0000000000 | 986 | 0 | 7 | 7 | 0.973427 | 0.973446 | 0.973419 | 0.000026 |
| 2d_tframe_logitavg_seed1 | all | 1.0000000000 | 1985 | 184 | 263 | 876 | 0.702723 | 0.716574 | 0.627915 | 0.088659 |
| 2d_tframe_logitavg_seed2 | meadow | 1.0000000000 | 44 | 0 | 7 | 7 | 0.568477 | 0.568593 | 0.568439 | 0.000154 |
| 2d_tframe_logitavg_seed2 | gopro_fisheye | 1.0000000000 | 122 | 0 | 0 | 0 | 0.466006 | 0.466006 | 0.466006 | 0.000000 |
| 2d_tframe_logitavg_seed2 | industrial | 0.9999997616 | 1 | 0 | 1 | 1 | 0.975638 | 0.975638 | 0.975638 | 0.000000 |
| 2d_tframe_logitavg_seed2 | all | 1.0000000000 | 166 | 0 | 34 | 34 | 0.768320 | 0.768346 | 0.768310 | 0.000036 |
| 2d_tframe_logitavg_seed3 | meadow | 1.0000000000 | 71 | 0 | 7 | 7 | 0.498594 | 0.498644 | 0.498567 | 0.000077 |
| 2d_tframe_logitavg_seed3 | gopro_fisheye | 1.0000000000 | 140 | 0 | 0 | 0 | 0.465605 | 0.465605 | 0.465605 | 0.000000 |
| 2d_tframe_logitavg_seed3 | industrial | 1.0000000000 | 3 | 0 | 0 | 0 | 0.977387 | 0.977387 | 0.977387 | 0.000000 |
| 2d_tframe_logitavg_seed3 | all | 1.0000000000 | 214 | 0 | 40 | 42 | 0.751001 | 0.751011 | 0.750992 | 0.000018 |
| tsm_seed1 | meadow | 1.0000000000 | 277 | 1 | 20 | 23 | 0.597452 | 0.598171 | 0.595433 | 0.002739 |
| tsm_seed1 | gopro_fisheye | 1.0000000000 | 215 | 0 | 0 | 0 | 0.466401 | 0.466401 | 0.466401 | 0.000000 |
| tsm_seed1 | industrial | 1.0000000000 | 107 | 0 | 3 | 3 | 0.959899 | 0.959901 | 0.959898 | 0.000003 |
| tsm_seed1 | all | 1.0000000000 | 599 | 1 | 44 | 48 | 0.753278 | 0.753514 | 0.752356 | 0.001158 |
| tsm_seed2 | meadow | 1.0000000000 | 46 | 0 | 1 | 1 | 0.650867 | 0.650877 | 0.650850 | 0.000027 |
| tsm_seed2 | gopro_fisheye | 0.9999998808 | 8 | 0 | 0 | 0 | 0.466347 | 0.466347 | 0.466347 | 0.000000 |
| tsm_seed2 | industrial | 0.9999971390 | 1 | 0 | 1 | 1 | 0.971174 | 0.971174 | 0.971174 | 0.000000 |
| tsm_seed2 | all | 1.0000000000 | 46 | 0 | 3 | 3 | 0.787695 | 0.787706 | 0.787691 | 0.000015 |
| tsm_seed3 | meadow | 1.0000000000 | 4 | 0 | 0 | 0 | 0.672029 | 0.672029 | 0.672029 | 0.000000 |
| tsm_seed3 | gopro_fisheye | 0.9999998808 | 3 | 0 | 0 | 0 | 0.466325 | 0.466325 | 0.466325 | 0.000000 |
| tsm_seed3 | industrial | 0.9999921322 | 1 | 0 | 0 | 0 | 0.976277 | 0.976277 | 0.976277 | 0.000000 |
| tsm_seed3 | all | 1.0000000000 | 4 | 0 | 5 | 8 | 0.797465 | 0.797465 | 0.797465 | 0.000000 |
| r3d_18_seed1 | meadow | 1.0000000000 | 4 | 0 | 3 | 3 | 0.751335 | 0.751342 | 0.751335 | 0.000007 |
| r3d_18_seed1 | gopro_fisheye | 1.0000000000 | 49 | 0 | 0 | 0 | 0.465803 | 0.465803 | 0.465803 | 0.000000 |
| r3d_18_seed1 | industrial | 1.0000000000 | 5 | 0 | 6 | 6 | 0.949623 | 0.949626 | 0.949622 | 0.000004 |
| r3d_18_seed1 | all | 1.0000000000 | 58 | 0 | 15 | 15 | 0.799956 | 0.799958 | 0.799954 | 0.000005 |
| r3d_18_seed2 | meadow | 1.0000000000 | 319 | 1 | 21 | 21 | 0.741889 | 0.742586 | 0.739649 | 0.002937 |
| r3d_18_seed2 | gopro_fisheye | 1.0000000000 | 100 | 0 | 0 | 0 | 0.466331 | 0.466331 | 0.466331 | 0.000000 |
| r3d_18_seed2 | industrial | 1.0000000000 | 78 | 0 | 19 | 19 | 0.909189 | 0.909194 | 0.909176 | 0.000019 |
| r3d_18_seed2 | all | 1.0000000000 | 497 | 1 | 57 | 58 | 0.773377 | 0.773605 | 0.772422 | 0.001183 |
| r3d_18_seed3 | meadow | 1.0000000000 | 7 | 0 | 3 | 3 | 0.741924 | 0.741937 | 0.741922 | 0.000015 |
| r3d_18_seed3 | gopro_fisheye | 1.0000000000 | 48 | 0 | 0 | 0 | 0.466111 | 0.466111 | 0.466111 | 0.000000 |
| r3d_18_seed3 | industrial | 1.0000000000 | 12 | 0 | 2 | 2 | 0.956219 | 0.956220 | 0.956219 | 0.000001 |
| r3d_18_seed3 | all | 1.0000000000 | 67 | 0 | 6 | 6 | 0.799242 | 0.799243 | 0.799240 | 0.000003 |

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
- As a share of band background, meadow false positives above the median
  are at most 0.941 per cent of any band (Arm 2, band 5) and at most 0.197 per
  cent of the scene's background in any run (B3 share).
- `GOPR5843_002` has a proposal ceiling of 0.3033, against 0.9160 to 0.9736
  for the other three meadow videos (B5).
- Tie order is immaterial to four decimal places in most runs. It is not in
  `2d_tframe_logitavg_seed1`, which has 182 meadow negatives scoring exactly
  1.0 tied with 644 positives: its meadow AP ranges from 0.388507 to 0.534083
  across tie orders against a committed 0.475025, and its pooled AP from
  0.627915 to 0.716574 against 0.702723. The next largest meadow spreads are
  0.002937 (`r3d_18_seed2`) and 0.002739 (`tsm_seed1`) (B6).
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

Frame index crossed with equivalent side, evaluated boxes and those with no
proposal at 0.5. Frames 3 to 149 and 150 to 806, the last evaluated centre:

| frames | under 12 px evaluated | under 12 px unmatched | 12 px and over evaluated | 12 px and over unmatched |
| --- | ---: | ---: | ---: | ---: |
| 3-149 | 147 | 144 | 0 | 0 |
| 150-806 | 218 | 178 | 439 | 107 |

No box on frames 3 to 149 has an equivalent side of 12 px or more.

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

That premise holds for the committed tie order only (B6). Positives first,
Arm 2 seed 1 rises to 0.534083, above seed 3's upper bound of 0.498644, and
the Arm 2 median seed becomes seed 1. For Arm 4, seed 2's range
(0.739649 to 0.742586) contains seed 3's (0.741922 to 0.741937), so the
median seed between them depends on tie order. The choice of seeds for D is
therefore not determined by the scores alone.

## Unavailable

- A3: the split of the 717 ignored validation proposals into coverage in
  (0, 0.5) and coverage >= 0.5 unassigned. Needs `data/proposals/proposals.csv`,
  which holds test rows and was not opened.
- A2: a frame-level derivation of the test exclusions. Needs test annotations.
- C: membership of stationary runs other than each track's longest. Not
  recorded by the committed measurement.
