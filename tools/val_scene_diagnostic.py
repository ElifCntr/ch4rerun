#!/usr/bin/env python3
"""
Validation-only scene diagnostics for meadow, fisheye and industrial.

READS ONLY VAL. Inputs are the val score file written by the val rehearsal of
tools/evaluate_final.py, the committed val results, the committed extraction
statistics, the committed negative draw record, the committed stratification
band edges, the committed per-box record and the committed stationarity
tracks. data/proposals/proposals.csv is NOT opened, because it carries test
rows. No video is decoded and no annotation file is read.

Every recomputed figure is asserted against its committed counterpart before
anything is written, and the script exits non-zero with a diff on mismatch.

WHAT IS COUNTED.
  B1  background proposals are label == negative, coverage exactly 0. Ignored
      proposals are reported beside them and never counted as background.
  B2  per run and per scene, the median score over that scene's positive
      proposals; a false positive is a negative scoring STRICTLY above it.
      Scores saturate at exactly 1.0 in some runs, where a strict count is
      zero by construction, so the count at or above the median and the
      number of positives at exactly 1.0 are reported beside it.
  B3  the false positives of B2 and the scene's positive proposals binned on
      the ten stratification bands, by np.digitize on the nine interior edges
      with right=False, the expression of tools/draw_negatives.py:109-112.
  B4  shortfall per band and scene, from reports/negative_draw.txt, checked
      against data/negatives/negatives_meta.json.
      Every background proposal of the scene is binned the same way, and
      the share of each band's background above the median is given per run.
  B5  per video, evaluated boxes, matched boxes and the proposal ceiling.
  B6  per run and scene, positives and negatives tied at the maximum score,
      and AP recomputed with EVERY tie in the ranking ordered positives first
      and negatives first. These bound the AP any tie order could give; the
      committed AP is the order of the score file under a stable sort.
  C   val fisheye ground-truth boxes at evaluated centres with no positive
      proposal, by frame, by equivalent side, by the two crossed, and by
      stationarity.

Equivalent-side bins are 4 px wide from 0 to 40 px. Chosen for display: ten
equal-width bins span the observed val fisheye range, 3.873 to 39.4208 px in
reports/instances_boxes.csv. Frame bins of 25 up to 150 are as requested.

Usage:
    python tools/val_scene_diagnostic.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics  # noqa: E402

SCORES = ROOT / "reports/val_final_scores.npz"
RESULTS = ROOT / "reports/val_final_results.json"
STATS = ROOT / "reports/extraction_stats.csv"
DRAW = ROOT / "reports/negative_draw.txt"
DRAW_META = ROOT / "data/negatives/negatives_meta.json"
EDGES = ROOT / "reports/stratification_band_edges.txt"
BOXES = ROOT / "reports/instances_boxes.csv"
STATION = ROOT / "reports/item_d_stationarity_tracks.csv"
OUT = ROOT / "reports"

ARMS = ["2d_single", "2d_tframe_logitavg", "tsm", "r3d_18"]
SEEDS = [1, 2, 3]
SCENES = ["meadow", "gopro_fisheye", "industrial"]
LEAD, TRAIL = 3, 4          # src/streaming_eval.py:41-43
FISHEYE = "gopro_fisheye"

failures = []


def check(name, got, want, tol=0.0):
    ok = (abs(got - want) <= tol) if isinstance(got, float) else got == want
    if not ok:
        failures.append(f"{name}: recomputed {got!r}, committed {want!r}")


def inner_edges():
    m = re.search(r"inner = \[([^\]]+)\]", EDGES.read_text())
    inner = [float(x) for x in m.group(1).split(",")]
    assert len(inner) == 9, inner
    return np.asarray(inner)


def read_draw():
    rows = {}
    pat = re.compile(r"^\s+(\d)\s+(\w+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)"
                     r"\s+([\d,]+)\s+([\d,]+)\s*$")
    for line in DRAW.read_text().splitlines():
        m = pat.match(line)
        if m:
            b, sc, *nums = m.groups()
            pos, quota, avail, drawn, short = (int(n.replace(",", ""))
                                               for n in nums)
            rows[(int(b), sc)] = dict(positives=pos, quota=quota,
                                      available=avail, drawn=drawn,
                                      short=short)
    meta = json.loads(DRAW_META.read_text())
    for c in meta["cells"]:
        r = rows[(c["band"], c["scene"])]
        check(f"draw {c['band']} {c['scene']} positives", r["positives"],
              c["positives"])
        check(f"draw {c['band']} {c['scene']} quota", r["quota"], c["quota"])
        check(f"draw {c['band']} {c['scene']} available", r["available"],
              c["available"])
        check(f"draw {c['band']} {c['scene']} short", r["short"],
              c["quota"] - min(c["quota"], c["available"]))
    check("draw cells", len(rows), len(meta["cells"]))
    check("draw shortfall total", sum(r["short"] for r in rows.values()),
          meta["shortfall_total"])
    return rows


def ap_tie_ordered(scores, labels, n_gt, positives_first):
    """AP with every tied score group ordered by label. The metric sorts with
    a stable argsort on -score, so presorting by (-score, label key) fixes
    the order inside each tie and leaves the metric itself unchanged."""
    keep = labels != metrics.IGNORED
    s, lab = scores[keep], labels[keep]
    key = (lab != metrics.POSITIVE) if positives_first else \
        (lab == metrics.POSITIVE)
    order = np.lexsort((key, -s))
    return metrics.average_precision(s[order], lab[order], n_gt)[0]


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    d = np.load(SCORES, allow_pickle=False)
    res = json.loads(RESULTS.read_text())
    labels, scenes = d["labels"], d["scenes"]
    videos, area = d["videos"], d["area_frac"]
    gt_key = d["gt_key"]
    tags = [f"{a}_seed{s}" for a in ARMS for s in SEEDS]
    log = []

    # ---- integrity: the score file is the one behind the committed results
    check("n_gt_boxes", res["n_gt_boxes"], 5242)
    for t in tags:
        r = res["runs"][t]
        ap, _, _, n_sc, n_ig = metrics.average_precision(
            d[t], labels, res["n_gt_boxes"], gt_key)
        check(f"{t} ap", ap, r["ap"], 1e-12)
        check(f"{t} n_scored", n_sc, r["n_scored"])
        for sc in SCENES:
            m = scenes == sc
            ps = r["per_scene"][sc]
            ap_s, _, _, n_sc_s, _ = metrics.average_precision(
                d[t][m], labels[m], ps["n_gt"], gt_key[m])
            check(f"{t} {sc} ap", ap_s, ps["ap"], 1e-12)
            check(f"{t} {sc} n_scored", n_sc_s, ps["n_scored"])

    stats = {}
    with open(STATS, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "val":
                stats[r["video"]] = r
    vids = sorted(stats)
    for v in vids:
        m = videos == v
        for lab in ("positive", "negative", "ignored"):
            check(f"{v} {lab}", int((labels[m] == lab).sum()),
                  int(stats[v][lab]))
    scene_of = {v: stats[v]["scene"] for v in vids}

    # ---- B1
    b1 = []
    for sc in SCENES:
        for v in [v for v in vids if scene_of[v] == sc]:
            s = stats[v]
            neg, cen = int(s["negative"]), int(s["valid_centres"])
            mat, ign = int(s["gt_matched"]), int(s["ignored"])
            b1.append([sc, v, cen, neg, f"{neg / cen:.1f}", mat,
                       f"{neg / mat:.1f}", ign])
        ss = [stats[v] for v in vids if scene_of[v] == sc]
        neg = sum(int(s["negative"]) for s in ss)
        cen = sum(int(s["valid_centres"]) for s in ss)
        mat = sum(int(s["gt_matched"]) for s in ss)
        ign = sum(int(s["ignored"]) for s in ss)
        b1.append([f"**{sc}**", "all", cen, neg, f"{neg / cen:.1f}", mat,
                   f"{neg / mat:.1f}", ign])
    log.append("## B1\n\n" + md_table(
        ["scene", "video", "evaluated centres", "background (negative)",
         "per frame", "matched drones", "per matched drone", "ignored"], b1))

    # ---- B2 and B3
    inner = inner_edges()
    band = np.digitize(area, inner, right=False)
    b2_rows, b2_csv, b3_csv = [], [], []
    medians = {}
    for t in tags:
        for sc in SCENES:
            m = scenes == sc
            med = float(np.median(d[t][m & (labels == "positive")]))
            medians[(t, sc)] = med
            fp = m & (labels == "negative") & (d[t] > med)
            fp_ge = m & (labels == "negative") & (d[t] >= med)
            sat = int((m & (labels == "positive") & (d[t] == 1.0)).sum())
            for v in [v for v in vids if scene_of[v] == sc]:
                n = int((fp & (videos == v)).sum())
                n_ge = int((fp_ge & (videos == v)).sum())
                b2_csv.append([t, sc, v, repr(med), n, n_ge, sat])
            hist = np.bincount(band[fp], minlength=10)
            b3_csv.append([t, sc, "false_positive_above_median",
                           *hist.tolist(), int(fp.sum())])
    for sc in SCENES:
        m = scenes == sc
        hist = np.bincount(band[m & (labels == "positive")], minlength=10)
        b3_csv.append(["all", sc, "matched_drone", *hist.tolist(),
                       int(hist.sum())])
        hist = np.bincount(band[m & (labels == "negative")], minlength=10)
        check(f"{sc} background binned", int(hist.sum()),
              sum(int(stats[v]["negative"]) for v in vids
                  if scene_of[v] == sc))
        b3_csv.append(["all", sc, "background", *hist.tolist(),
                       int(hist.sum())])

    for sc in SCENES:
        vs = [v for v in vids if scene_of[v] == sc]
        rows = []
        for t in tags:
            mine = [r for r in b2_csv if r[0] == t and r[1] == sc]
            counts = [r[4] for r in mine]
            rows.append([t, f"{medians[(t, sc)]:.10f}", mine[0][6], *counts,
                         sum(counts), sum(r[5] for r in mine)])
        log.append(f"## B2 {sc}\n\n" + md_table(
            ["run", "median TP score", "TPs at exactly 1.0", *vs,
             "scene total, > median", "scene total, >= median"], rows))

    rows = [[t, repr(res["runs"][t]["per_scene"]["meadow"]["ap"])]
            for t in tags]
    log.append("## Meadow AP per run, full precision\n\n"
               + md_table(["run", "meadow AP"], rows))

    for sc in SCENES:
        mine = [r for r in b3_csv if r[1] == sc]
        rows = [[r[0] if r[0] != "all" else f"**{r[2].replace('_', ' ')}**",
                 *r[3:]] for r in mine]
        log.append(f"## B3 {sc}\n\n" + md_table(
            ["run", *[f"b{i}" for i in range(10)], "total"], rows))
        bg = next(r for r in mine if r[2] == "background")[3:]
        rows = [[r[0], *[f"{100 * f / b:.3f}" if b else "-"
                         for f, b in zip(r[3:], bg)]]
                for r in mine if r[0] != "all"]
        log.append(f"## B3 {sc}, per cent of band background above the "
                   f"median TP score\n\n" + md_table(
                       ["run", *[f"b{i}" for i in range(10)], "total"], rows))

    # ---- B5
    rows = []
    for sc in SCENES:
        vs = [v for v in vids if scene_of[v] == sc]
        for v in vs:
            ev_n, mat = int(stats[v]["gt_boxes_in_valid_window"]), int(
                stats[v]["gt_matched"])
            check(f"{v} matched vs positives", mat,
                  int(((videos == v) & (labels == "positive")).sum()))
            rows.append([sc, v, ev_n, mat, f"{mat / ev_n:.4f}"])
        ev_n = sum(int(stats[v]["gt_boxes_in_valid_window"]) for v in vs)
        mat = sum(int(stats[v]["gt_matched"]) for v in vs)
        check(f"{sc} evaluated boxes", ev_n, res["n_gt_by_scene"][sc])
        check(f"{sc} ceiling", mat / ev_n,
              res["runs"][tags[0]]["per_scene"][sc]["ceiling"], 1e-15)
        rows.append([f"**{sc}**", "all", ev_n, mat, f"{mat / ev_n:.4f}"])
    log.append("## B5 proposal ceiling per video\n\n" + md_table(
        ["scene", "video", "evaluated boxes", "matched", "ceiling"], rows))

    # ---- B6
    rows, b6_csv = [], []
    for t in tags:
        for sc in SCENES + ["all"]:
            m = np.ones(labels.shape, bool) if sc == "all" else scenes == sc
            n_gt = res["n_gt_boxes"] if sc == "all" else \
                res["runs"][t]["per_scene"][sc]["n_gt"]
            committed = res["runs"][t]["ap"] if sc == "all" else \
                res["runs"][t]["per_scene"][sc]["ap"]
            x, lab = d[t][m], labels[m]
            top = x[lab != "ignored"].max()
            n_pos = int(((x == top) & (lab == "positive")).sum())
            n_neg = int(((x == top) & (lab == "negative")).sum())
            k = lab != "ignored"
            u, inv = np.unique(x[k], return_inverse=True)
            gp = np.bincount(inv, weights=(lab[k] == "positive"),
                             minlength=u.size)
            gn = np.bincount(inv, minlength=u.size) - gp
            mixed = (gp > 0) & (gn > 0)
            n_mixed = int(mixed.sum())
            n_mixed_neg = int(gn[mixed].sum())
            hi = ap_tie_ordered(x, lab, n_gt, True)
            lo = ap_tie_ordered(x, lab, n_gt, False)
            check(f"{t} {sc} committed AP within tie bounds",
                  lo - 1e-12 <= committed <= hi + 1e-12, True)
            b6_csv.append([t, sc, repr(float(top)), n_pos, n_neg, n_mixed,
                           n_mixed_neg, repr(committed), repr(hi), repr(lo)])
            rows.append([t, sc, f"{top:.10f}", n_pos, n_neg, n_mixed,
                         n_mixed_neg,
                         f"{committed:.6f}", f"{hi:.6f}", f"{lo:.6f}",
                         f"{hi - lo:.6f}"])
    log.append("## B6 ties at the maximum score, and AP under tie order\n\n"
               + md_table(["run", "scene", "maximum score",
                           "positives at max", "negatives at max",
                           "mixed-label tie groups, any score",
                           "negatives in them", "committed AP", "AP ties positives first",
                           "AP ties negatives first", "spread"], rows))

    # ---- B4
    draw = read_draw()
    rows = []
    for b in range(10):
        row = [b]
        for sc in SCENES:
            c = draw.get((b, sc))
            row += [c["quota"], c["drawn"], c["short"]] if c else ["-"] * 3
        rows.append(row)
    hdr = ["band"] + [f"{sc} {k}" for sc in SCENES
                      for k in ("quota", "drawn", "short")]
    log.append("## B4\n\n" + md_table(hdr, rows))

    # ---- C
    n_dec = int(stats["gopro_005"]["decoded_frames"])
    matched_frames = Counter()
    for k in gt_key[(videos == "gopro_005") & (labels == "positive")]:
        v, f, gi = k.split(":")
        check(f"fisheye gt_index at {f}", gi, "0")
        matched_frames[int(f)] += 1
    check("fisheye matched boxes", sum(matched_frames.values()),
          int(stats["gopro_005"]["gt_matched"]))
    check("fisheye one positive per frame", max(matched_frames.values()), 1)

    st = next(r for r in csv.DictReader(open(STATION, newline=""))
              if r["video"] == "gopro_005")
    a0, alen = int(st["anchored_run_start_frame"]), int(
        st["anchored_run_frames"])
    p0, plen = int(st["pairwise_run_start_frame"]), int(
        st["pairwise_run_frames"])

    boxes = [r for r in csv.DictReader(open(BOXES, newline=""))
             if r["video"] == "gopro_005"]
    check("fisheye split boxes", len(boxes), 810)
    check("fisheye one track", {r["track_id"] for r in boxes}, {st["track_id"]})
    ev = [r for r in boxes if LEAD <= int(r["frame"]) <= n_dec - 1 - TRAIL]
    check("fisheye evaluated boxes", len(ev),
          res["n_gt_by_scene"][FISHEYE])
    miss = [r for r in ev if int(r["frame"]) not in matched_frames]
    hit = [r for r in ev if int(r["frame"]) in matched_frames]
    check("fisheye unmatched", len(miss), len(ev) - len(matched_frames))

    def fbin(f):
        return f"{(f // 25) * 25}-{(f // 25) * 25 + 24}" if f < 150 \
            else f"150-{n_dec - 1}"

    def sbin(s):
        lo = int(s // 4) * 4
        return f"{lo}-{lo + 4}"

    fb_order = [f"{i}-{i + 24}" for i in range(0, 150, 25)] + \
        [f"150-{n_dec - 1}"]
    sb_order = [f"{i}-{i + 4}" for i in range(0, 40, 4)]
    c_csv = []
    for name, key, order in (("frame", lambda r: fbin(int(r["frame"])),
                              fb_order),
                             ("equiv_side_px",
                              lambda r: sbin(float(r["equiv_side"])),
                              sb_order)):
        cm, ch = Counter(map(key, miss)), Counter(map(key, hit))
        check(f"C {name} bins cover", set(cm) | set(ch) <= set(order), True)
        rows = []
        for b in order:
            n = cm[b] + ch[b]
            rows.append([b, n, ch[b], cm[b],
                         f"{cm[b] / n:.3f}" if n else "-"])
            c_csv.append([name, b, n, ch[b], cm[b]])
        rows.append(["**total**", len(ev), len(hit), len(miss),
                     f"{len(miss) / len(ev):.3f}"])
        log.append(f"## C by {name}\n\n" + md_table(
            [name, "evaluated boxes", "matched", "no proposal at 0.5",
             "share unmatched"], rows))

    rows = []
    for fl, ff in (("3-149", lambda f: f < 150),
                   (f"150-{n_dec - 1 - TRAIL}", lambda f: f >= 150)):
        row = [fl]
        for sl, sf in (("under 12 px", lambda x: x < 12),
                       ("12 px and over", lambda x: x >= 12)):
            cell = [r for r in ev if ff(int(r["frame"]))
                    and sf(float(r["equiv_side"]))]
            nm = sum(1 for r in cell if int(r["frame"]) not in matched_frames)
            row += [len(cell), nm]
            c_csv.append(["frame_x_side", f"{fl} | {sl}", len(cell),
                          len(cell) - nm, nm])
        rows.append(row)
    check("C cross-table total", sum(r[1] + r[3] for r in rows), len(ev))
    check("C cross-table unmatched", sum(r[2] + r[4] for r in rows),
          len(miss))
    log.append("## C frame against equivalent side\n\n" + md_table(
        ["frames", "under 12 px evaluated", "under 12 px unmatched",
         "12 px and over evaluated", "12 px and over unmatched"], rows))

    for label, s0, n in (("anchored (primary)", a0, alen),
                         ("pairwise (diagnostic)", p0, plen)):
        def inrun(r):
            return s0 <= int(r["frame"]) <= s0 + n - 1
        rows = []
        for tag, f in (("in run", inrun), ("outside run",
                                            lambda r: not inrun(r))):
            nm = sum(1 for r in miss if f(r))
            nh = sum(1 for r in hit if f(r))
            rows.append([tag, nm + nh, nh, nm,
                         f"{nm / (nm + nh):.3f}" if nm + nh else "-"])
            c_csv.append([f"stationary_{label.split()[0]}", tag, nm + nh,
                          nh, nm])
        log.append(f"## C stationarity, {label}, run frames {s0}-"
                   f"{s0 + n - 1}\n\n" + md_table(
                       ["", "evaluated boxes", "matched",
                        "no proposal at 0.5", "share unmatched"], rows))
    log.append(f"decoded frames gopro_005: {n_dec}; evaluated centres "
               f"{LEAD}-{n_dec - 1 - TRAIL}")

    if failures:
        print("FAIL recomputed figures disagree with committed ones:")
        for f in failures:
            print("  " + f)
        sys.exit(1)

    def write(name, header, rows):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    write("val_scene_diagnostic_b2.csv",
          ["run", "scene", "video", "median_tp_score", "fp_above_median",
           "fp_at_or_above_median", "scene_tp_at_exactly_1"],
          b2_csv)
    write("val_scene_diagnostic_b3.csv",
          ["run", "scene", "set", *[f"band{i}" for i in range(10)], "total"],
          b3_csv)
    write("val_scene_diagnostic_b6.csv",
          ["run", "scene", "max_score", "positives_at_max",
           "negatives_at_max", "mixed_label_tie_groups",
           "negatives_in_mixed_groups", "committed_ap", "ap_ties_positives_first",
           "ap_ties_negatives_first"], b6_csv)
    write("val_scene_diagnostic_c.csv",
          ["breakdown", "bin", "evaluated_boxes", "matched", "unmatched"],
          c_csv)
    text = "\n\n".join(log) + "\n"
    (OUT / "val_scene_diagnostic.log").write_text(text)
    print(text)
    print("OK every recomputed figure matches its committed counterpart")


if __name__ == "__main__":
    main()
