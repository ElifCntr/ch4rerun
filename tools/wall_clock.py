#!/usr/bin/env python3
"""
Decompose the three training wall-clock totals: reports/wall_clock.md and
reports/wall_clock.csv.

  27.7 h  pretrained twelve, reports/matrix_results.txt
  47.9 h  scratch twelve,    reports/scratch/matrix_results.txt
  12.2 h  scratch 2D nine,   recorded in no committed file; reproduced here

Each total is what tools/collate_runs.py:240-244 prints: the sum over every
epoch of every run of train_s + eval_s from runs*/<tag>/epochs.csv. Both
committed totals are re-derived and asserted at their printed precision.

Beyond the totals, two quantities the totals exclude are reported where an
on-disk trace exists, and as unavailable where none does:

  full pass   the end-of-run full validation pass, from the gap between the
              mtime of epochs.csv (its last flush, after the final epoch) and
              of summary.json (written after the full pass and the score
              file). Filesystem mtimes are not committed; they are recorded in
              reports/wall_clock.csv by this script. A gap of 60 s or less
              is treated as no trace: in the nine scratch 2D directories
              every file carries one common mtime, so the gap measures
              nothing about the pass.
  elapsed     process start to process end, from runs/queue.log, which
              timestamps the start and end of nine pretrained runs.

READ ONLY. No model is run and no score file is opened.

Usage:
    python tools/wall_clock.py
"""

from __future__ import annotations

import csv
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["2d_single", "2d_tframe_logitavg", "tsm", "r3d_18"]
SEEDS = [1, 2, 3]
OUT = ROOT / "reports"
COPY_WINDOW_S = 60.0
QUEUE = re.compile(r"^(\S+) (start|end) (\S+) seed (\d+)")

failures = []


def check(name, ok, detail=""):
    if not ok:
        failures.append(f"{name}: {detail}")


def md_table(header, rows, n_text=1):
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join(["---"] * n_text
                             + ["---:"] * (len(header) - n_text)) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def committed_total(path):
    m = re.search(r"MEASURED WALL CLOCK across (\d+) runs: ([0-9.]+) hours",
                  path.read_text())
    return int(m.group(1)), m.group(2)


def queue_elapsed():
    starts, out = {}, {}
    for line in (ROOT / "runs/queue.log").read_text().splitlines():
        m = QUEUE.match(line)
        if not m:
            continue
        t = datetime.fromisoformat(m.group(1))
        key = f"{m.group(3)}_seed{m.group(4)}"
        if m.group(2) == "start":
            starts[key] = t
        else:
            out[key] = (t - starts[key]).total_seconds()
    return out


def h(x):
    return f"{x / 3600:.4f}"


def main():
    elapsed = queue_elapsed()
    rows = []
    for regime, d in (("pretrained", "runs"), ("scratch", "runs_scratch")):
        for a in ARMS:
            for s in SEEDS:
                tag = f"{a}_seed{s}"
                rd = ROOT / d / tag
                ep = list(csv.DictReader(open(rd / "epochs.csv",
                                              newline="")))
                tr = sum(float(e["train_s"]) for e in ep)
                ev = sum(float(e["eval_s"]) for e in ep)
                gap = ((rd / "summary.json").stat().st_mtime
                       - (rd / "epochs.csv").stat().st_mtime)
                full = gap if gap > COPY_WINDOW_S else None
                el = elapsed.get(tag) if regime == "pretrained" else None
                rem = (el - tr - ev - full
                       if el is not None and full is not None else None)
                rows.append({"regime": regime, "run": tag, "arm": a,
                             "epochs": len(ep), "train_s": tr, "eval_s": ev,
                             "full_pass_s": full, "elapsed_s": el,
                             "remainder_s": rem})

    groups = [
        ("pretrained twelve", "27.7",
         [r for r in rows if r["regime"] == "pretrained"],
         "reports/matrix_results.txt"),
        ("scratch twelve", "47.9",
         [r for r in rows if r["regime"] == "scratch"],
         "reports/scratch/matrix_results.txt"),
        ("scratch 2D nine", "12.2",
         [r for r in rows if r["regime"] == "scratch"
          and r["arm"] != "r3d_18"], None),
    ]
    for name, quoted, rs, path in groups:
        tot = sum(r["train_s"] + r["eval_s"] for r in rs)
        check(f"{name} reproduces {quoted} h", f"{tot / 3600:.1f}" == quoted,
              f"{tot / 3600:.1f}")
        if path:
            n, shown = committed_total(ROOT / path)
            check(f"{path} total", (n, shown) == (len(rs), quoted),
                  f"{n} runs, {shown} h")

    if failures:
        print("FAIL recomputed figures disagree with committed ones:")
        for f in failures:
            print("  " + f)
        sys.exit(1)

    with open(OUT / "wall_clock.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = ["regime", "run", "epochs", "train_s", "eval_s",
                "full_pass_s", "elapsed_s", "remainder_s"]
        w.writerow(keys)
        for r in rows:
            w.writerow([("" if r[k] is None else
                         (f"{r[k]:.1f}" if isinstance(r[k], float)
                          else r[k])) for k in keys])

    def fmt(x):
        return "unavailable" if x is None else f"{x:.1f}"

    L = []
    total_rows = []
    for name, quoted, rs, path in groups:
        tr = sum(r["train_s"] for r in rs)
        ev = sum(r["eval_s"] for r in rs)
        total_rows.append([name, quoted, path and f"`{path}`" or
                           "no committed file", len(rs), f"{tr:.1f}", h(tr),
                           f"{ev:.1f}", h(ev), f"{tr + ev:.1f}", h(tr + ev),
                           "0", "0"])
    L.append(md_table(["runs", "quoted total, h", "recorded in", "runs",
                       "sum train_s, s", "h", "sum eval_s, s", "h",
                       "train + eval, s", "h",
                       "full pass included, s", "remainder, s"],
                      total_rows, n_text=3))

    per = []
    for r in rows:
        per.append([r["run"] if r["regime"] == "pretrained"
                    else f"scratch {r['run']}", r["epochs"],
                    f"{r['train_s']:.1f}", f"{r['eval_s']:.1f}",
                    fmt(r["full_pass_s"]), fmt(r["elapsed_s"]),
                    fmt(r["remainder_s"])])
    L.append(md_table(["run", "epochs", "sum train_s", "sum eval_s",
                       "full pass, mtime gap", "elapsed, queue.log",
                       "remainder"], per))

    sub = []
    for name, _, rs, _ in groups:
        fp = [r["full_pass_s"] for r in rs if r["full_pass_s"] is not None]
        el = [r for r in rs if r["elapsed_s"] is not None]
        sub.append([name, f"{len(fp)} of {len(rs)}",
                    f"{sum(fp):.1f}" if fp else "unavailable",
                    h(sum(fp)) if fp else "unavailable",
                    f"{len(el)} of {len(rs)}"])
    L.append(md_table(["runs", "runs with a full-pass trace",
                       "sum of traced full passes, s", "h",
                       "runs with elapsed time"], sub))

    el = [r for r in rows if r["remainder_s"] is not None]
    L.append(md_table(
        ["runs with all four parts", "train_s", "eval_s", "full pass",
         "remainder", "elapsed"],
        [[f"{len(el)} pretrained runs in runs/queue.log",
          f"{sum(r['train_s'] for r in el):.1f}",
          f"{sum(r['eval_s'] for r in el):.1f}",
          f"{sum(r['full_pass_s'] for r in el):.1f}",
          f"{sum(r['remainder_s'] for r in el):.1f}",
          f"{sum(r['elapsed_s'] for r in el):.1f}"]]))
    text = "\n\n".join(L) + "\n"
    (OUT / "wall_clock.log").write_text(text)
    print(text)
    print("OK both committed totals and the 12.2 h figure reproduce")


if __name__ == "__main__":
    main()
