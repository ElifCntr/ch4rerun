#!/usr/bin/env python3
"""
Tie-robust AP and threshold tie dependence, from the existing score files.

No model is run, no video or annotation file is opened, and no checkpoint or
threshold is changed. Report only.

SCORE FILES READ, and the committed figures each is checked against:
  val, training pass   runs/<tag>/val_scores.npz and
                       runs_scratch/<tag>/val_scores.npz, written by
                       tools/train_arm.py at the selected checkpoint;
                       committed AP in the sibling summary.json. This is
                       the file the operating thresholds were selected on.
  val, final pass      reports/val_final_scores.npz, written by the val
                       rehearsal of tools/evaluate_final.py; committed AP in
                       reports/val_final_results.json. Pretrained only.
  test, final pass     reports/test_final_scores.npz, written by the single
                       test pass; committed AP in
                       reports/test_final_results.json. Pretrained only.
                       No test score file exists for the scratch runs.

Every committed AP and every committed threshold is recomputed with the
committed functions and asserted before anything is reported; the script
exits non-zero with a diff on mismatch.

Usage:
    python tools/tie_robust_ap.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src import metrics, tie_ap  # noqa: E402
from evaluate_final import max_f1_threshold  # noqa: E402

ARMS = ["2d_single", "2d_tframe_logitavg", "tsm", "r3d_18"]
SEEDS = [1, 2, 3]
TAGS = [f"{a}_seed{s}" for a in ARMS for s in SEEDS]
GROUPS = ["all", "gopro_fisheye", "industrial", "meadow"]
OUT = ROOT / "reports"

failures = []


def check(name, got, want, tol=0.0):
    if isinstance(got, float) and isinstance(want, float):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    if not ok:
        failures.append(f"{name}: recomputed {got!r}, committed {want!r}")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * 2 + ["---:"] * (len(header) - 2))
           + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def sources():
    """(source, regime, tag, scores, labels, scenes, committed) per run."""
    vf = np.load(ROOT / "reports/val_final_scores.npz")
    vf_res = json.loads((ROOT / "reports/val_final_results.json").read_text())
    tf = np.load(ROOT / "reports/test_final_scores.npz")
    tf_res = json.loads((ROOT / "reports/test_final_results.json")
                        .read_text())
    for regime, runs_dir in (("pretrained", "runs"),
                             ("scratch", "runs_scratch")):
        for t in TAGS:
            d = np.load(ROOT / runs_dir / t / "val_scores.npz")
            sm = json.loads((ROOT / runs_dir / t / "summary.json")
                            .read_text())
            committed = {"all": (sm["val_ap_full"], sm["val_gt_boxes"])}
            for g, v in sm["per_scene"].items():
                committed[g] = (v["ap"], v["n_gt"])
            yield ("val, training pass", regime, t, d["scores"],
                   d["labels"], d["scenes"], committed)
    for name, f, res in (("val, final pass", vf, vf_res),
                         ("test, final pass", tf, tf_res)):
        for t in TAGS:
            r = res["runs"][t]
            committed = {"all": (r["ap"], res["n_gt_boxes"])}
            for g, v in r["per_scene"].items():
                committed[g] = (v["ap"], v["n_gt"])
            yield (name, "pretrained", t, f[t], f["labels"], f["scenes"],
                   committed)


def main():
    log, ap_rows = [], []

    # ---- 1. what the files store
    lines = []
    for p in (["reports/val_final_scores.npz", "reports/test_final_scores.npz"]
              + [f"{rd}/{t}/val_scores.npz" for rd in ("runs", "runs_scratch")
                 for t in TAGS]):
        d = np.load(ROOT / p)
        keys = [k for k in d.files if k in TAGS or k == "scores"]
        for k in keys:
            x = d[k]
            f32 = bool(np.all(x.astype(np.float32).astype(np.float64) == x))
            lines.append([p, k, str(x.dtype), f32, repr(float(x.min())),
                          repr(float(x.max())),
                          int((x == 1.0).sum()), int(np.unique(x).size),
                          x.size])
            check(f"{p}:{k} in [0, 1]",
                  bool(x.min() >= 0.0 and x.max() <= 1.0), True)
    log.append("## Storage\n\n" + md_table(
        ["file", "array", "dtype", "every value exact in float32", "min",
         "max", "values exactly 1.0", "distinct values", "values"], lines))

    # ---- 3. AP four ways
    for src, regime, t, sc, lab, scn, committed in sources():
        for g in GROUPS:
            m = np.ones(lab.shape, bool) if g == "all" else scn == g
            c_ap, n_gt = committed[g]
            ap_c = metrics.average_precision(sc[m], lab[m], n_gt)[0]
            check(f"{src} {regime} {t} {g} committed AP", ap_c, c_ap, 1e-12)
            gr = tie_ap.grouped_average_precision(sc[m], lab[m], n_gt)
            hi = tie_ap.tie_ordered_average_precision(sc[m], lab[m], n_gt,
                                                      True)
            lo = tie_ap.tie_ordered_average_precision(sc[m], lab[m], n_gt,
                                                      False)
            # the committed AP is one tie order, so it lies within the
            # bounds; grouped AP is not a tie order and need not
            check(f"{src} {regime} {t} {g} committed within bounds",
                  lo - 1e-12 <= c_ap <= hi + 1e-12, True)
            ap_rows.append([src, regime, t, g, n_gt, repr(c_ap), repr(gr),
                            repr(hi), repr(lo)])

    for src, regime in (("val, training pass", "pretrained"),
                        ("val, training pass", "scratch"),
                        ("val, final pass", "pretrained"),
                        ("test, final pass", "pretrained")):
        rows = []
        for r in ap_rows:
            if r[0] != src or r[1] != regime:
                continue
            c, gr, hi, lo = (float(x) for x in r[5:9])
            rows.append([r[2], r[3], f"{c:.6f}", f"{gr:.6f}", f"{hi:.6f}",
                         f"{lo:.6f}", f"{gr - c:+.6f}", f"{hi - lo:.6f}"])
        log.append(f"## AP, {src}, {regime}\n\n" + md_table(
            ["run", "scope", "committed", "grouped", "ties positives first",
             "ties negatives first", "grouped minus committed",
             "bound spread"], rows))

    # arm means across seeds, sample sd as tools/evaluate_final.py prints
    def mean_sd(xs):
        m = sum(xs) / len(xs)
        return m, (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    rows = []
    for src, regime in (("val, training pass", "pretrained"),
                        ("val, training pass", "scratch"),
                        ("val, final pass", "pretrained"),
                        ("test, final pass", "pretrained")):
        for a in ARMS:
            for g in GROUPS:
                mine = [r for r in ap_rows if r[0] == src and r[1] == regime
                        and r[2].startswith(a + "_seed") and r[3] == g]
                check(f"{src} {regime} {a} {g} seeds", len(mine), 3)
                cm, cs = mean_sd([float(r[5]) for r in mine])
                gm, gs = mean_sd([float(r[6]) for r in mine])
                rows.append([f"{src}, {regime}", a, g,
                             f"{cm:.4f} +/- {cs:.4f}",
                             f"{gm:.4f} +/- {gs:.4f}", f"{gm - cm:+.4f}"])
    log.append("## Arm means across three seeds\n\n" + md_table(
        ["source", "arm", "scope", "committed", "grouped",
         "grouped minus committed"], rows))

    # ---- 4. threshold selection
    vf = np.load(ROOT / "reports/val_final_scores.npz")
    vf_res = json.loads((ROOT / "reports/val_final_results.json").read_text())
    tf = np.load(ROOT / "reports/test_final_scores.npz")
    tf_res = json.loads((ROOT / "reports/test_final_results.json")
                        .read_text())
    th_rows, th_csv = [], []
    for t in TAGS:
        d = np.load(ROOT / "runs" / t / "val_scores.npz")
        n_gt = json.loads((ROOT / "runs" / t / "summary.json")
                          .read_text())["val_gt_boxes"]
        s, lab = d["scores"], d["labels"]
        com = max_f1_threshold(s, lab, n_gt)
        for res, nm in ((vf_res, "val_final"), (tf_res, "test_final")):
            for k in ("threshold", "f1", "precision", "recall", "rank"):
                check(f"{t} {nm} val_threshold.{k}", com[k],
                      res["runs"][t]["val_threshold"][k],
                      0.0 if k in ("threshold", "rank") else 1e-12)
        pf = max_f1_threshold(*tie_ap.tie_ordered(s, lab, True), n_gt)
        nf = max_f1_threshold(*tie_ap.tie_ordered(s, lab, False), n_gt)
        gr = tie_ap.grouped_max_f1(s, lab, n_gt)

        thr = com["threshold"]
        at = s == thr
        n_pos_tie = int((at & (lab == "positive")).sum())
        n_neg_tie = int((at & (lab == "negative")).sum())
        # the whole tie group admitted, as recall_at_score does
        whole = metrics.recall_at_score(s, lab, n_gt, thr)
        mid_tie = whole["n_selected"] != com["rank"]

        downstream = {}
        for nm, f, res in (("val_final", vf, vf_res),
                           ("test_final", tf, tf_res)):
            ng = res["n_gt_boxes"]
            committed_at = res["runs"][t]["at_threshold"]
            here = metrics.recall_at_score(f[t], f["labels"], ng, thr)
            for k in ("tp", "fp", "recall", "precision"):
                check(f"{t} {nm} at_threshold.{k}", here[k],
                      committed_at[k], 0.0 if k in ("tp", "fp") else 1e-12)
            downstream[nm] = {
                v: metrics.recall_at_score(f[t], f["labels"], ng,
                                           x["threshold"])
                for v, x in (("committed", com), ("pos_first", pf),
                             ("neg_first", nf), ("grouped", gr))}
        same_thr = len({com["threshold"], pf["threshold"], nf["threshold"],
                        gr["threshold"]}) == 1
        same_test = len({(x["tp"], x["fp"]) for x in
                         downstream["test_final"].values()}) == 1
        same_val = len({(x["tp"], x["fp"]) for x in
                        downstream["val_final"].values()}) == 1
        th_csv.append([t, repr(com["threshold"]), repr(pf["threshold"]),
                       repr(nf["threshold"]), repr(gr["threshold"]),
                       com["rank"], whole["n_selected"], n_pos_tie,
                       n_neg_tie, repr(com["precision"]),
                       repr(whole["precision"]), repr(com["recall"]),
                       repr(whole["recall"]),
                       *[downstream["test_final"][v][k]
                         for v in ("committed", "pos_first", "neg_first",
                                   "grouped") for k in ("tp", "fp")]])
        th_rows.append([t, f"{thr:.10f}", "yes" if same_thr else "NO",
                        n_pos_tie, n_neg_tie, com["rank"],
                        whole["n_selected"], "yes" if mid_tie else "no",
                        f"{com['precision']:.6f}",
                        f"{whole['precision']:.6f}",
                        f"{com['recall']:.6f}", f"{whole['recall']:.6f}",
                        "yes" if same_val else "NO",
                        "yes" if same_test else "NO"])
    log.append("## Threshold selection\n\n" + md_table(
        ["run", "committed threshold", "same threshold under all four",
         "val positives at threshold", "val negatives at threshold",
         "committed rank", "proposals at score >= threshold",
         "rank falls inside a tie", "reported val precision",
         "val precision, whole tie", "reported val recall",
         "val recall, whole tie", "val-final TP/FP identical",
         "test TP/FP identical"], th_rows))
    diff = [r for r in th_csv if len(set(r[1:5])) > 1]
    for r in diff:
        log.append(f"threshold differs: {r[0]} committed {r[1]} "
                   f"pos-first {r[2]} neg-first {r[3]} grouped {r[4]}; "
                   f"test TP/FP committed {r[13]}/{r[14]}, pos-first "
                   f"{r[15]}/{r[16]}, neg-first {r[17]}/{r[18]}, grouped "
                   f"{r[19]}/{r[20]}")

    if failures:
        print("FAIL recomputed figures disagree with committed ones:")
        for f in failures:
            print("  " + f)
        sys.exit(1)

    with open(OUT / "tie_robust_ap.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "regime", "run", "scope", "n_gt",
                    "committed_ap", "grouped_ap", "ap_ties_positives_first",
                    "ap_ties_negatives_first"])
        w.writerows(ap_rows)
    with open(OUT / "tie_robust_thresholds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "threshold_committed", "threshold_pos_first",
                    "threshold_neg_first", "threshold_grouped",
                    "committed_rank", "n_at_or_above_threshold",
                    "val_pos_at_threshold", "val_neg_at_threshold",
                    "reported_val_precision", "whole_tie_val_precision",
                    "reported_val_recall", "whole_tie_val_recall",
                    *[f"test_{k}_{v}" for v in ("committed", "pos_first",
                                                "neg_first", "grouped")
                      for k in ("tp", "fp")]])
        w.writerows(th_csv)
    text = "\n\n".join(log) + "\n"
    (OUT / "tie_robust_ap.log").write_text(text)
    print(text)
    print("OK every committed AP and threshold reproduces exactly")


if __name__ == "__main__":
    main()
