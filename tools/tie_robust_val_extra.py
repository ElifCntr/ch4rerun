#!/usr/bin/env python3
"""
Two validation-only additions to reports/tie_robust_ap.md.

  F2  The flip-fix probe, runs_flipfix/2d_single_seed2: committed, grouped and
      tie-ordered AP, pooled and per scene, from its training-pass score file.
  B   Validation meadow per video, twelve pretrained runs: grouped AP
      restricted to each meadow video (its proposals and its evaluated boxes),
      and meadow grouped AP with each video left out in turn.

VALIDATION ONLY. No test file is read. No model is run, no video or
annotation file is opened, and no checkpoint or threshold is changed.

SCORE FILES: runs/<tag>/val_scores.npz and runs_flipfix/2d_single_seed2/
val_scores.npz, the training-pass files written by tools/train_arm.py at each
run's selected checkpoint. Committed AP is read from the sibling summary.json
and reproduced exactly before anything is reported.

EVALUATED BOXES PER VIDEO: `counted_in_window` in reports/window_exclusions.csv,
asserted to sum to each run's committed meadow n_gt.

Usage:
    python tools/tie_robust_val_extra.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics, tie_ap  # noqa: E402

ARMS = ["2d_single", "2d_tframe_logitavg", "tsm", "r3d_18"]
ARM_NO = {a: i + 1 for i, a in enumerate(ARMS)}
SEEDS = [1, 2, 3]
GROUPS = ["all", "gopro_fisheye", "industrial", "meadow"]
OUT = ROOT / "reports"

failures = []

# scene-level grouped AP committed at e5a2200, val training pass, pretrained
COMMITTED_GROUPED = {
    r["run"]: r["grouped_ap"]
    for r in csv.DictReader(open(OUT / "tie_robust_ap.csv", newline=""))
    if r["source"] == "val, training pass" and r["regime"] == "pretrained"
    and r["scope"] == "meadow"}


def check(name, ok, detail=""):
    if not ok:
        failures.append(f"{name} {detail}")


def md_table(header, rows, n_text=1):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * n_text
                             + ["---:"] * (len(header) - n_text)) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def load(run_dir):
    d = np.load(run_dir / "val_scores.npz")
    sm = json.loads((run_dir / "summary.json").read_text())
    return d, sm


def four_ways(s, lab, n_gt):
    return (metrics.average_precision(s, lab, n_gt)[0],
            tie_ap.grouped_average_precision(s, lab, n_gt),
            tie_ap.tie_ordered_average_precision(s, lab, n_gt, True),
            tie_ap.tie_ordered_average_precision(s, lab, n_gt, False))


def flipfix(log):
    d, sm = load(ROOT / "runs_flipfix" / "2d_single_seed2")
    s, lab, scn = d["scores"], d["labels"], d["scenes"]
    committed = {"all": (sm["val_ap_full"], sm["val_gt_boxes"])}
    for g, v in sm["per_scene"].items():
        committed[g] = (v["ap"], v["n_gt"])
    rows, csv_rows = [], []
    for g in GROUPS:
        m = np.ones(lab.shape, bool) if g == "all" else scn == g
        c_ap, n_gt = committed[g]
        c, gr, hi, lo = four_ways(s[m], lab[m], n_gt)
        check(f"flipfix {g} committed AP", abs(c - c_ap) <= 1e-12,
              f"recomputed {c!r}, committed {c_ap!r}")
        check(f"flipfix {g} committed within bounds",
              lo - 1e-12 <= c_ap <= hi + 1e-12)
        csv_rows.append(["val, training pass", "flipfix", "2d_single_seed2",
                         g, n_gt, repr(c_ap), repr(gr), repr(hi), repr(lo)])
        rows.append([g, n_gt, f"{c_ap:.6f}", f"{gr:.6f}", f"{hi:.6f}",
                     f"{lo:.6f}", f"{gr - c_ap:+.6f}", f"{hi - lo:.6f}"])
    log.append("## F2. Flip-fix probe, val, training pass\n\n" + md_table(
        ["scope", "evaluated boxes", "committed", "grouped",
         "ties positives first", "ties negatives first",
         "grouped minus committed", "bound spread"], rows))
    with open(OUT / "tie_robust_flipfix.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "regime", "run", "scope", "n_gt",
                    "committed_ap", "grouped_ap", "ap_ties_positives_first",
                    "ap_ties_negatives_first"])
        w.writerows(csv_rows)


def meadow_videos(log):
    n_gt_video = {}
    with open(OUT / "window_exclusions.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "val" and r["scene"] == "meadow":
                n_gt_video[r["video"]] = int(r["counted_in_window"])
    videos = sorted(n_gt_video)
    check("four meadow videos", len(videos) == 4, str(videos))

    per = {}            # (tag, scope) -> grouped AP; scope is video or -video
    csv_rows = []
    for a in ARMS:
        for sd in SEEDS:
            tag = f"{a}_seed{sd}"
            d, sm = load(ROOT / "runs" / tag)
            s, lab, scn, vid = (d["scores"], d["labels"], d["scenes"],
                                d["videos"])
            meadow = scn == "meadow"
            n_meadow = sm["per_scene"]["meadow"]["n_gt"]
            check(f"{tag} meadow box sum",
                  sum(n_gt_video.values()) == n_meadow,
                  f"{sum(n_gt_video.values())} vs {n_meadow}")
            check(f"{tag} meadow videos",
                  sorted(set(vid[meadow])) == videos)
            c = metrics.average_precision(s[meadow], lab[meadow],
                                          n_meadow)[0]
            check(f"{tag} meadow committed AP",
                  abs(c - sm["per_scene"]["meadow"]["ap"]) <= 1e-12,
                  f"recomputed {c!r}, committed "
                  f"{sm['per_scene']['meadow']['ap']!r}")
            full = tie_ap.grouped_average_precision(s[meadow], lab[meadow],
                                                    n_meadow)
            per[(tag, "meadow")] = full
            check(f"{tag} meadow grouped against tie_robust_ap.csv",
                  repr(full) == COMMITTED_GROUPED[tag],
                  f"{full!r} vs {COMMITTED_GROUPED[tag]!r}")
            csv_rows.append([tag, "meadow, all four videos", n_meadow,
                             int((meadow & (lab == metrics.POSITIVE)).sum()),
                             repr(full)])
            for v in videos:
                m = vid == v
                n = n_gt_video[v]
                g = tie_ap.grouped_average_precision(s[m], lab[m], n)
                per[(tag, v)] = g
                csv_rows.append([tag, v, n,
                                 int((m & (lab == metrics.POSITIVE)).sum()),
                                 repr(g)])
                m = meadow & (vid != v)
                n = n_meadow - n_gt_video[v]
                g = tie_ap.grouped_average_precision(s[m], lab[m], n)
                per[(tag, "-" + v)] = g
                csv_rows.append([tag, f"meadow without {v}", n,
                                 int((m & (lab == metrics.POSITIVE)).sum()),
                                 repr(g)])

    with open(OUT / "tie_robust_meadow_videos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "scope", "evaluated_boxes",
                    "proposals_labelled_positive", "grouped_ap"])
        w.writerows(csv_rows)

    def block(title, scopes, labels):
        rows = []
        for a in ARMS:
            for sc, lb in zip(scopes, labels):
                xs = [per[(f"{a}_seed{s}", sc)] for s in SEEDS]
                rows.append([f"Arm {ARM_NO[a]} ({a})", lb,
                             *[f"{x:.4f}" for x in xs],
                             f"{st.mean(xs):.4f}", f"{st.stdev(xs):.4f}"])
        return f"### {title}\n\n" + md_table(
            ["arm", "scope", "seed 1", "seed 2", "seed 3", "mean",
             "sd"], rows, n_text=2)

    # labels are identical in every run's file, so the matched count and
    # the ceiling are properties of the proposals; asserted, not assumed
    matched = {}
    for r in csv_rows:
        matched.setdefault(r[1], set()).add(r[3])
    check("matched counts identical across runs",
          all(len(x) == 1 for x in matched.values()))
    box_rows = []
    for v, sc in [(v, v) for v in videos] + [("meadow, all four",
                                              "meadow, all four videos")]:
        n = (n_gt_video[v] if v in n_gt_video
             else sum(n_gt_video.values()))
        k = next(iter(matched[sc]))
        box_rows.append([v, n, k, f"{k / n:.4f}"])
    log.append("## B. Validation meadow per video, training pass\n\n"
               "### Evaluated boxes and proposal ceiling per video\n\n"
               + md_table(["video", "evaluated boxes",
                           "proposals labelled positive", "ceiling"],
                          box_rows))
    log.append(block("Grouped AP, each video alone",
                     ["meadow"] + videos, ["all four"] + videos))
    log.append(block("Grouped AP, meadow with one video left out",
                     ["meadow"] + ["-" + v for v in videos],
                     ["none left out"] + [f"without {v}" for v in videos]))
    # descriptive: does Arm 4's lowest seed exceed every other arm's highest
    # seed, in each scope
    lines = []
    for sc in ["meadow"] + videos + ["-" + v for v in videos]:
        lo4 = min(per[(f"r3d_18_seed{s}", sc)] for s in SEEDS)
        hi_other = max(per[(f"{a}_seed{s}", sc)] for a in ARMS[:3]
                       for s in SEEDS)
        lines.append([sc if not sc.startswith("-") else f"without {sc[1:]}",
                      f"{lo4:.4f}", f"{hi_other:.4f}",
                      "yes" if lo4 > hi_other else "no"])
    log.append("### Arm 4 lowest seed against the highest seed of Arms 1-3"
               "\n\n" + md_table(["scope", "Arm 4 lowest seed",
                                   "Arms 1-3 highest seed",
                                   "Arm 4 lowest is higher"], lines))
    return per, videos


def main():
    log = []
    flipfix(log)
    meadow_videos(log)
    if failures:
        print("FAIL recomputed figures disagree with committed ones:")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    text = "\n\n".join(log) + "\n"
    (OUT / "tie_robust_val_extra.log").write_text(text)
    print(text)
    print("OK every committed AP reproduces exactly")


if __name__ == "__main__":
    main()
