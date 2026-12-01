#!/usr/bin/env python3
"""
Regenerate every Results table from committed files: reports/results_tables.md
and reports/results_tables_derived.csv.

INPUTS, all committed:
  reports/tie_robust_ap.csv          committed, grouped and tie-ordered AP for
                                     every run, source and scope
  runs*/<tag>/summary.json           best and stopping epoch, subset AP,
                                     validation ceilings and evaluated boxes
  runs*/<tag>/epochs.csv             train_s, and subset AP for the plateau
  reports/test_final_results.json    test ceilings and evaluated boxes
  reports/matrix_results.txt and     the per-run flip regime
  reports/scratch/matrix_results.txt
  reports/epoch_traces.csv           per-epoch subset AP, for the plateau
                                     spread check from displayed values

No score file is opened. Test AP comes from reports/tie_robust_ap.csv, so
reports/test_final_scores.npz is not read.

RULES, from the task that produced this file:
  - every AP is grouped AP to four places, except the training-behaviour
    table and the subset AP column of the appendix, which stay on the
    original computation because per-epoch subset scores were not saved;
  - derived cells (means, standard deviations, differences, headroom,
    ratios) are computed from unrounded values, and every derived cell is
    then recomputed from its DISPLAYED inputs and compared at its last
    digit; each one that does not reproduce is listed;
  - main-text row labels carry both names, "Arm 1, 2d_single"; the appendix
    run table uses harness strings alone.

Standard deviations are sample standard deviations over three seeds
(statistics.stdev), as tools/collate_runs.py and tools/evaluate_final.py
report them.

Usage:
    python tools/results_tables.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"

ARMS = ["2d_single", "2d_tframe_logitavg", "tsm", "r3d_18"]
LABEL = {a: f"Arm {i + 1}, {a}" for i, a in enumerate(ARMS)}
SEEDS = [1, 2, 3]
SCOPES = ["all", "gopro_fisheye", "industrial", "meadow"]
SCOPE_NAME = {"all": "pooled", "gopro_fisheye": "fisheye",
              "industrial": "industrial", "meadow": "meadow"}
VAL_TR = "val, training pass"
TEST = "test, final pass"
VAL_PASS = ("Validation values are from the training pass: the full uncapped "
            "validation pass that `tools/train_arm.py` runs once at each "
            "run's selected checkpoint (`runs*/<tag>/val_scores.npz`), the "
            "pass on which the operating thresholds were selected.")
TEST_PASS = ("Test values are from the single test pass of 4 September 2026 "
             "(`reports/test_final_scores.npz`), taken from "
             "`reports/tie_robust_ap.csv`.")

failures = []


def check(name, ok, detail=""):
    if not ok:
        failures.append(f"{name}: {detail}")


# ------------------------------------------------------------------ inputs

def load_ap():
    ap = {}
    with open(OUT / "tie_robust_ap.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            ap[(r["source"], r["regime"], r["run"], r["scope"])] = {
                "committed": float(r["committed_ap"]),
                "grouped": float(r["grouped_ap"]),
                "hi": float(r["ap_ties_positives_first"]),
                "lo": float(r["ap_ties_negatives_first"]),
                "n_gt": int(r["n_gt"])}
    return ap


def load_flip(path):
    out = {}
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) == 11 and f[0] in ARMS:
            out[f"{f[0]}_seed{f[1]}"] = f[10]
    return out


def load_runs(d):
    runs = {}
    for a in ARMS:
        for s in SEEDS:
            tag = f"{a}_seed{s}"
            sm = json.loads((ROOT / d / tag / "summary.json").read_text())
            ep = list(csv.DictReader(open(ROOT / d / tag / "epochs.csv",
                                          newline="")))
            sm["_train_s"] = sum(float(e["train_s"]) for e in ep)
            sm["_tail"] = [float(e["subset_ap"]) for e in ep][-5:]
            runs[tag] = sm
    return runs


# ------------------------------------------------------------------ cells

def f4(x):
    return f"{x:.4f}"


def s4(x):
    return f"{x:+.4f}"


def pct(x):
    return f"{100 * x:.1f}%"


def num(s):
    """Parse the leading number of a displayed cell."""
    return float(s.split()[0].replace(",", "").rstrip("%"))


def pnum(s):
    return num(s) / 100.0


class Table:
    def __init__(self, key, title, caption, header, n_text=1):
        self.key, self.title, self.caption = key, title, caption
        self.header, self.n_text = header, n_text
        self.rows, self.derived = [], []

    def add(self, row):
        self.rows.append([str(x) for x in row])

    def derive(self, row_label, col, shown, fn, inputs, fmt, parse=num):
        """Record a derived cell: `shown` was computed from unrounded
        values; `fn` applied to the parsed DISPLAYED `inputs` and formatted
        with `fmt` must give the same string at the last digit."""
        again = fmt(fn([parse(x) for x in inputs]))
        self.derived.append([self.key, row_label, col, shown, again,
                             " ; ".join(inputs), again == shown])

    def md(self):
        out = [f"### {self.title}", "", self.caption, "",
               "| " + " | ".join(self.header) + " |",
               "| " + " | ".join(["---"] * self.n_text + ["---:"] *
                                 (len(self.header) - self.n_text)) + " |"]
        out += ["| " + " | ".join(r) + " |" for r in self.rows]
        return "\n".join(out)


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    return st.stdev(xs)


# ------------------------------------------------------------------ tables

def main():
    ap = load_ap()
    pre = load_runs("runs")
    scr = load_runs("runs_scratch")
    flip_pre = load_flip(OUT / "matrix_results.txt")
    flip_scr = load_flip(OUT / "scratch" / "matrix_results.txt")
    test = json.loads((OUT / "test_final_results.json").read_text())

    # every grouped/committed value used is reconciled to its summary.json
    for regime, runs in (("pretrained", pre), ("scratch", scr)):
        for tag, sm in runs.items():
            check(f"{regime} {tag} pooled committed",
                  ap[(VAL_TR, regime, tag, "all")]["committed"]
                  == sm["val_ap_full"])
            for sc in SCOPES[1:]:
                check(f"{regime} {tag} {sc} committed",
                      ap[(VAL_TR, regime, tag, sc)]["committed"]
                      == sm["per_scene"][sc]["ap"])
    for tag in pre:
        check(f"test {tag} committed",
              ap[(TEST, "pretrained", tag, "all")]["committed"]
              == test["runs"][tag]["ap"])

    # ceilings: identical in every validation summary
    ceil = {"val": {}, "test": {}}
    ref = pre["2d_single_seed1"]
    ceil["val"]["all"] = (ref["val_gt_boxes"], ref["val_proposal_ceiling"])
    for sc in SCOPES[1:]:
        ceil["val"][sc] = (ref["per_scene"][sc]["n_gt"],
                           ref["per_scene"][sc]["ceiling"])
    for runs in (pre, scr):
        for tag, sm in runs.items():
            check(f"{tag} val ceiling identical",
                  (sm["val_gt_boxes"], sm["val_proposal_ceiling"])
                  == ceil["val"]["all"])
    ceil["test"]["all"] = (test["n_gt_boxes"], test["proposal_ceiling"])
    trun = test["runs"]["2d_single_seed1"]
    for sc in SCOPES[1:]:
        ceil["test"][sc] = (trun["per_scene"][sc]["n_gt"],
                            trun["per_scene"][sc]["ceiling"])
    for tag in pre:
        for sc in SCOPES[1:]:
            check(f"{tag} test ceiling identical",
                  test["runs"][tag]["per_scene"][sc]["ceiling"]
                  == ceil["test"][sc][1])
    matched = {}
    for split in ("val", "test"):
        for sc in SCOPES:
            n, c = ceil[split][sc]
            k = c * n
            check(f"{split} {sc} matched count integral",
                  abs(k - round(k)) < 1e-6, repr(k))
            matched[(split, sc)] = int(round(k))

    def g(source, regime, tag, sc, kind="grouped"):
        return ap[(source, regime, tag, sc)][kind]

    tables = []

    # T1. proposal ceiling
    t = Table("T1", "Table R1. Proposal ceiling",
              "Fraction of evaluated ground-truth boxes with at least one "
              "proposal labelled positive (coverage >= 0.5, greedy "
              "one-to-one), pooled and per scene. Evaluated boxes exclude "
              "the first three and last four decoded frames of each video. "
              "No classifier can exceed these values. Validation: "
              "`runs/<tag>/summary.json`, identical in all 24 runs. Test: "
              "`reports/test_final_results.json`.",
              ["split", "scope", "evaluated boxes",
               "boxes with a positive proposal", "ceiling"], n_text=2)
    for split, nm in (("val", "validation"), ("test", "test")):
        for sc in SCOPES:
            n, c = ceil[split][sc]
            k = matched[(split, sc)]
            t.add([nm, SCOPE_NAME[sc], f"{n:,}", f"{k:,}", f4(c)])
            t.derive(f"{nm} {SCOPE_NAME[sc]}", "ceiling", f4(c),
                     lambda v: v[0] / v[1], [f"{k:,}", f"{n:,}"], f4)
    tables.append(t)

    # T2 / T4. pooled AP by arm, per seed
    def pooled(key, title, source, split, extra):
        n, c = ceil[split]["all"]
        t = Table(key, title,
                  f"Grouped AP, pooled over the three evaluated scenes, per "
                  f"seed, with the mean and sample standard deviation over "
                  f"seeds, the pooled proposal ceiling (Table R1) and the "
                  f"share of the ceiling the mean reaches. {extra} For Arm "
                  f"2 seed 1 the range of the original computation over tie "
                  f"orders is given in brackets beside its grouped value "
                  f"(Table R7).",
                  ["arm", "seed 1", "seed 2", "seed 3", "mean", "sd",
                   "ceiling", "headroom used"])
        for a in ARMS:
            xs = [g(source, "pretrained", f"{a}_seed{s}", "all")
                  for s in SEEDS]
            cells = [f4(x) for x in xs]
            if a == "2d_tframe_logitavg":
                r = ap[(source, "pretrained", f"{a}_seed1", "all")]
                cells[0] += f" [{f4(r['lo'])}, {f4(r['hi'])}]"
            m, d = mean(xs), sd(xs)
            t.add([LABEL[a], *cells, f4(m), f4(d), f4(c), pct(m / c)])
            t.derive(LABEL[a], "mean", f4(m), mean, cells, f4)
            t.derive(LABEL[a], "sd", f4(d), sd, cells, f4)
            t.derive(LABEL[a], "headroom used", pct(m / c),
                     lambda v: v[0] / v[1], [f4(m), f4(c)], pct)
        return t

    tables.append(pooled("T2", "Table R2. Validation AP by arm, pooled",
                         VAL_TR, "val", VAL_PASS))

    # T3 / T5. per scene arm means
    def by_scene(key, title, source, split, extra):
        hdr = ["arm"]
        for sc in SCOPES[1:]:
            hdr += [f"{SCOPE_NAME[sc]} mean", "sd", "ceiling minus mean"]
        t = Table(key, title,
                  f"Grouped AP per scene, mean and sample standard deviation "
                  f"over three seeds, and the gap from the mean to the "
                  f"scene's proposal ceiling (Table R1). A small gap means "
                  f"the scene is proposal-limited, a large one "
                  f"classifier-limited. {extra}", hdr)
        crow = ["proposal ceiling"]
        for sc in SCOPES[1:]:
            crow += [f4(ceil[split][sc][1]), "", ""]
        t.add(crow)
        for a in ARMS:
            row = [LABEL[a]]
            for sc in SCOPES[1:]:
                xs = [g(source, "pretrained", f"{a}_seed{s}", sc)
                      for s in SEEDS]
                m, d, c = mean(xs), sd(xs), ceil[split][sc][1]
                row += [f4(m), f4(d), f4(c - m)]
                seeds_shown = [f4(x) for x in xs]
                t.derive(LABEL[a], f"{SCOPE_NAME[sc]} mean", f4(m), mean,
                         seeds_shown, f4)
                t.derive(LABEL[a], f"{SCOPE_NAME[sc]} sd", f4(d), sd,
                         seeds_shown, f4)
                t.derive(LABEL[a], f"{SCOPE_NAME[sc]} ceiling minus mean",
                         f4(c - m), lambda v: v[0] - v[1], [f4(c), f4(m)],
                         f4)
            t.add(row)
        t.caption += (" The per-seed values behind each mean and sd are in "
                      "Table A2; for Arm 2 seed 1 the tie-order range of the "
                      "original computation is in Table R7.")
        return t

    tables.append(by_scene("T3", "Table R3. Validation AP by scene",
                           VAL_TR, "val", VAL_PASS))
    tables.append(pooled("T4", "Table R4. Test AP by arm, pooled",
                         TEST, "test", TEST_PASS))
    tables.append(by_scene("T5", "Table R5. Test AP by scene",
                           TEST, "test", TEST_PASS))

    # T6. validation to test
    hdr = ["arm"]
    for sc in SCOPES:
        hdr += [f"{SCOPE_NAME[sc]} val", "test", "test minus val"]
    t = Table("T6", "Table R6. Validation to test, arm means",
              "Grouped AP, mean over three seeds, on validation and on test, "
              "and the difference. " + VAL_PASS + " " + TEST_PASS +
              " The two splits differ in scene mix and in per-scene ceiling "
              "(Table R1), so the pooled difference is not separable from "
              "the scene mixture. The means are those of Tables R2 to R5, "
              "where their derivation from the seeds is checked.", hdr)
    for a in ARMS:
        row = [LABEL[a]]
        for sc in SCOPES:
            v = mean([g(VAL_TR, "pretrained", f"{a}_seed{s}", sc)
                      for s in SEEDS])
            te = mean([g(TEST, "pretrained", f"{a}_seed{s}", sc)
                       for s in SEEDS])
            row += [f4(v), f4(te), s4(te - v)]
            t.derive(LABEL[a], f"{SCOPE_NAME[sc]} test minus val",
                     s4(te - v), lambda x: x[0] - x[1], [f4(te), f4(v)], s4)
        t.add(row)
    tables.append(t)

    # T7. Arm 2 seed 1, tie-order range
    t = Table("T7", "Table R7. Arm 2, 2d_tframe_logitavg, seed 1: grouped AP "
              "and the tie-order range of the original computation",
              "This run's scores saturate at 1.0 for many proposals of both "
              "labels, so the original computation, which ranks tied scores "
              "in score-file order, depends on that order. The range runs "
              "from ties ordered negatives first to positives first. "
              "Grouped AP is not a tie order and can lie slightly above the "
              "range (`reports/tie_robust_ap.md`, section 2). "
              + VAL_PASS + " " + TEST_PASS,
              ["split", "scope", "grouped", "original, as committed",
               "original, negatives first", "original, positives first",
               "range width"], n_text=2)
    for source, nm in ((VAL_TR, "validation"), (TEST, "test")):
        for sc in SCOPES:
            r = ap[(source, "pretrained", "2d_tframe_logitavg_seed1", sc)]
            t.add([nm, SCOPE_NAME[sc], f4(r["grouped"]), f4(r["committed"]),
                   f4(r["lo"]), f4(r["hi"]), f4(r["hi"] - r["lo"])])
            t.derive(f"{nm} {SCOPE_NAME[sc]}", "range width",
                     f4(r["hi"] - r["lo"]), lambda x: x[0] - x[1],
                     [f4(r["hi"]), f4(r["lo"])], f4)
    tables.append(t)

    # T8. pretrained against scratch, validation
    hdr = ["arm", "flip regime, pretrained", "flip regime, scratch"]
    for sc in SCOPES:
        hdr += [f"{SCOPE_NAME[sc]} pretrained", "scratch",
                "pretrained minus scratch"]
    t = Table("T8", "Table R8. Pretrained against from-scratch, validation",
              "Grouped AP, mean over three seeds, for the twelve pretrained "
              "and the twelve from-scratch runs. " + VAL_PASS + " No test "
              "pass exists for the from-scratch runs. The `r3d_18` row "
              "crosses flip regimes: its pretrained runs were trained under "
              "the constant flip and its from-scratch runs under the "
              "honoured coin toss (`docs/STAGE_SCOPE.md`, the flip regime "
              "ruling of 30 August 2026); the other three rows are "
              "same-regime. Per-seed values are in Table A2.", hdr,
              n_text=3)
    for a in ARMS:
        fp = {flip_pre[f"{a}_seed{s}"] for s in SEEDS}
        fs = {flip_scr[f"{a}_seed{s}"] for s in SEEDS}
        check(f"{a} one flip regime per arm", len(fp) == len(fs) == 1)
        row = [LABEL[a], fp.pop(), fs.pop()]
        for sc in SCOPES:
            p = mean([g(VAL_TR, "pretrained", f"{a}_seed{s}", sc)
                      for s in SEEDS])
            q = mean([g(VAL_TR, "scratch", f"{a}_seed{s}", sc)
                      for s in SEEDS])
            row += [f4(p), f4(q), s4(p - q)]
            for regime, x in (("pretrained", p), ("scratch", q)):
                t.derive(LABEL[a], f"{SCOPE_NAME[sc]} {regime}", f4(x), mean,
                         [f4(g(VAL_TR, regime, f"{a}_seed{s}", sc))
                          for s in SEEDS], f4)
            t.derive(LABEL[a], f"{SCOPE_NAME[sc]} pretrained minus scratch",
                     s4(p - q), lambda x: x[0] - x[1], [f4(p), f4(q)], s4)
        t.add(row)
    tables.append(t)

    # T9. training behaviour, original computation
    t = Table("T9", "Table R9. Training behaviour, pretrained runs",
              "Selected (best) epoch, stopping epoch, subset AP at the "
              "selected epoch, full validation AP, their gap, and the "
              "plateau spread (sample standard deviation of subset AP over "
              "the last five epochs, which are the five after the selected "
              "epoch in every run). **Both subset AP and full AP are on the "
              "original computation, not grouped**, because the per-epoch "
              "subset scores were not saved and subset AP cannot be "
              "recomputed with ties grouped (`reports/epoch_traces.md`, A5); "
              "full AP is kept on the same computation so that the gap "
              "compares like with like. Full AP is from the training-pass "
              "validation file. Sources: `runs/<tag>/summary.json` and "
              "`runs/<tag>/epochs.csv`. The per-epoch subset AP behind each "
              "plateau spread is displayed in `reports/epoch_traces.md`, A2.",
              ["run", "best", "stop", "subset AP", "full AP",
               "subset minus full", "plateau spread"])
    traces = {}
    with open(OUT / "epoch_traces.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            traces.setdefault(r["run"], []).append(float(r["subset_ap"]))
    gaps = []
    for a in ARMS:
        for s in SEEDS:
            tag = f"{a}_seed{s}"
            sm = pre[tag]
            lab = f"{LABEL[a]}, seed {s}"
            gp = sm["best_subset_ap"] - sm["val_ap_full"]
            gaps.append(gp)
            psd = sd(sm["_tail"])
            check(f"{tag} tail agrees with epoch_traces.csv",
                  traces[tag][-5:] == sm["_tail"])
            t.add([lab, sm["best_epoch"], sm["epochs_run"],
                   f4(sm["best_subset_ap"]), f4(sm["val_ap_full"]), s4(gp),
                   f4(psd)])
            t.derive(lab, "subset minus full", s4(gp),
                     lambda x: x[0] - x[1],
                     [f4(sm["best_subset_ap"]), f4(sm["val_ap_full"])], s4)
            # displayed inputs: the per-epoch subset AP at four places in
            # reports/epoch_traces.md
            t.derive(lab, "plateau spread", f4(psd), sd,
                     [f4(x) for x in sm["_tail"]], f4)
    t.add(["mean over twelve runs", "", "", "", "", s4(mean(gaps)), ""])
    t.add(["sd over twelve runs", "", "", "", "", f4(sd(gaps)), ""])
    shown = [r[5] for r in t.rows[:12]]
    t.derive("mean over twelve runs", "subset minus full", s4(mean(gaps)),
             mean, shown, s4)
    t.derive("sd over twelve runs", "subset minus full", f4(sd(gaps)), sd,
             shown, f4)
    tables.append(t)

    # A1. appendix run table
    t = Table("A1", "Table A1. Appendix run table",
              "Every run of the matrix and of the from-scratch baseline, "
              "harness strings. init: pretrained (ImageNet or Kinetics "
              "weights) or scratch. flip: constant, every training tubelet "
              "flipped, the defect fixed in `008b7bf`; coin-toss, hflip_p "
              "honoured; read from `reports/matrix_results.txt` and "
              "`reports/scratch/matrix_results.txt`. best and stop are the "
              "selected and stopping epochs. **subset AP is on the original "
              "computation**, since per-epoch subset scores were not saved; "
              "**full AP is grouped**, from the training-pass validation "
              "file. train_s is the sum of per-epoch training time from "
              "`epochs.csv`, excluding subset evaluation and the full pass "
              "(`reports/wall_clock.md`). The schedule steps at epochs 10 "
              "and 20.",
              ["arm", "seed", "init", "flip", "best", "stop", "subset AP",
               "full AP", "train_s"], n_text=4)
    for init, runs, flips in (("pretrained", pre, flip_pre),
                              ("scratch", scr, flip_scr)):
        for a in ARMS:
            for s in SEEDS:
                tag = f"{a}_seed{s}"
                sm = runs[tag]
                t.add([a, s, init, flips[tag], sm["best_epoch"],
                       sm["epochs_run"], f4(sm["best_subset_ap"]),
                       f4(g(VAL_TR, init, tag, "all")),
                       f"{sm['_train_s']:.0f}"])
    tables.append(t)

    # A2. per run, per scope
    hdr = ["run", "init"] + [f"val {SCOPE_NAME[sc]}" for sc in SCOPES] + \
        [f"test {SCOPE_NAME[sc]}" for sc in SCOPES]
    t = Table("A2", "Table A2. Grouped AP per run, pooled and per scene",
              "Harness strings. Grouped AP to four places. " + VAL_PASS +
              " " + TEST_PASS + " No test pass exists for the from-scratch "
              "runs. These are the displayed inputs of the means and "
              "standard deviations in Tables R3, R5 and R8.", hdr, n_text=2)
    for init in ("pretrained", "scratch"):
        for a in ARMS:
            for s in SEEDS:
                tag = f"{a}_seed{s}"
                row = [tag, init] + [f4(g(VAL_TR, init, tag, sc))
                                     for sc in SCOPES]
                row += ([f4(g(TEST, init, tag, sc)) for sc in SCOPES]
                        if init == "pretrained" else ["no test pass"] * 4)
                t.add(row)
    tables.append(t)

    if failures:
        print("FAIL inputs disagree:")
        for f in failures:
            print("  " + f)
        sys.exit(1)

    # which displayed arm-level values differ from the committed matrix
    # reports, which are on the original computation
    changed = []
    for regime, runs, path in (("pretrained", pre, "matrix_results.txt"),
                               ("scratch", scr,
                                "scratch/matrix_results.txt")):
        txt = (OUT / path).read_text().splitlines()
        for a in ARMS:
            line = next(x for x in txt if x.strip().startswith(a + " ")
                        and "+/-" in x)
            f = line.split()
            was = f"{f[1]} +/- {f[3]}"
            xs = [g(VAL_TR, regime, f"{a}_seed{s}", "all") for s in SEEDS]
            now = f"{f4(mean(xs))} +/- {f4(sd(xs))}"
            changed.append([f"reports/{path}", "val pooled, mean +/- sd",
                            a, was, now, "same" if was == now else
                            "differs"])
            line = next(x for x in txt if x.strip().startswith(a + " ")
                        and "+/-" not in x and len(x.split()) == 4)
            for sc, v in zip(SCOPES[1:], line.split()[1:]):
                xs = [g(VAL_TR, regime, f"{a}_seed{s}", sc) for s in SEEDS]
                now = f4(mean(xs))
                changed.append([f"reports/{path}", f"val {SCOPE_NAME[sc]}, "
                                "mean", a, v, now,
                                "same" if v == now else "differs"])
    cmp_md = "\n".join(
        ["| committed report | cell | arm | committed, original "
         "computation | grouped | |", "| --- | --- | --- | ---: | ---: | --- |"]
        + [f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |"
           for r in changed])
    n_diff = sum(r[5] == "differs" for r in changed)

    derived = [d for t in tables for d in t.derived]
    bad = [d for d in derived if not d[6]]
    with open(OUT / "results_tables_derived.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["table", "row", "column", "displayed",
                    "recomputed_from_displayed_inputs", "displayed_inputs",
                    "reproduces"])
        w.writerows(derived)

    body = "\n\n".join(t.md() for t in tables)
    lines = [f"| {d[0]} | {d[1]} | {d[2]} | {d[3]} | {d[4]} | {d[5]} |"
             for d in bad]
    nonrep = (f"{len(bad)} of {len(derived)} derived cells do not reproduce "
              f"from their displayed inputs at the last digit. Each is "
              f"listed with the value its displayed inputs give.\n\n"
              "| table | row | column | displayed | from displayed inputs | "
              "displayed inputs |\n| --- | --- | --- | ---: | ---: | --- |\n"
              + "\n".join(lines)) if bad else (
              f"All {len(derived)} derived cells reproduce from their "
              f"displayed inputs at the last digit.")
    by_table = {}
    for d in derived:
        by_table.setdefault(d[0], [0, 0])
        by_table[d[0]][0] += 1
        by_table[d[0]][1] += (not d[6])
    summary = "\n".join(
        ["| table | derived cells | not reproducing |",
         "| --- | ---: | ---: |"]
        + [f"| {k} | {v[0]} | {v[1]} |" for k, v in by_table.items()])
    cmp_head = (f"{n_diff} of {len(changed)} arm-level cells of the two "
                f"committed matrix reports differ at four places when "
                f"recomputed with grouped AP.")
    (OUT / "results_tables.log").write_text(
        body + "\n\n" + summary + "\n\n" + nonrep + "\n\n" + cmp_head
        + "\n\n" + cmp_md + "\n")
    print(cmp_head)
    print(cmp_md)
    print(body)
    print()
    print(summary)
    print()
    print(nonrep)


if __name__ == "__main__":
    main()
