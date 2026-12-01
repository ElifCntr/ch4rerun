#!/usr/bin/env python3
"""
Per-epoch record of the twelve pretrained runs: reports/epoch_traces.md,
reports/epoch_traces.csv, reports/epoch_traces_selection.csv and
figures/epoch_traces.{pdf,png}.

READ ONLY. Inputs are the committed runs/<tag>/epochs.csv, summary.json and
console logs runs/log_<arm>_<seed>.txt, reports/matrix_results.txt, the ruled
block of configs/ch4.yaml, and the on-disk checkpoints runs/<tag>/best.pt,
which are opened only to read their stored epoch and subset AP. No model is
run and no score file is opened.

ASSERTED before anything is reported, exit non-zero with a diff otherwise:
  - every epochs.csv row agrees with its console-log line at the printed
    precision (loss and subset AP to four places);
  - the logged learning rate equals the MultiStepLR value after `epoch`
    scheduler steps, which is what tools/train_arm.py:228 writes, since
    sched.step() at :209 runs before the row is written;
  - replaying the selection rule `if ap > best_ap` (tools/train_arm.py:220)
    over the subset AP column reproduces summary.json best_epoch and
    best_subset_ap, and the patience rule reproduces epochs_run;
  - best.pt stores that epoch and that subset AP;
  - the plateau spread, computed as tools/collate_runs.py does (sample
    standard deviation of the last five subset AP values), reproduces the
    plateau_sd column of reports/matrix_results.txt at four places.

THE LEARNING RATE COLUMN. epochs.csv records the rate AFTER the epoch's
scheduler step, so the row for epoch 10 shows 1e-4 although epoch 10 trained
at 1e-3. Both are reported: `lr_logged` as written, `lr_in_force` the rate
during the epoch, base_lr * gamma ** (number of milestones <= epoch - 1).

Usage:
    python tools/epoch_traces.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.ruled import ruled  # noqa: E402

ARMS = ["2d_single", "2d_tframe_logitavg", "tsm", "r3d_18"]
ARM_NO = {a: i + 1 for i, a in enumerate(ARMS)}
SEEDS = [1, 2, 3]
TAGS = [(a, s, f"{a}_seed{s}") for a in ARMS for s in SEEDS]
OUT = ROOT / "reports"
FIG = ROOT / "figures"
EPOCH_LINE = re.compile(r"^\s+epoch\s+(\d+)\s+loss\s+([0-9.]+)\s+subset AP\s+"
                        r"([0-9.]+)\s+best")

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


def git_tracked(path):
    r = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)],
                       cwd=ROOT, capture_output=True)
    return r.returncode == 0


def committed_plateau():
    """plateau_sd per run as displayed in reports/matrix_results.txt."""
    out = {}
    for line in (OUT / "matrix_results.txt").read_text().splitlines():
        f = line.split()
        if len(f) == 11 and f[0] in ARMS:
            out[f"{f[0]}_seed{f[1]}"] = f[7]
    return out


def main():
    cfg = load_config(ROOT / "configs/ch4.yaml")
    base = ruled(cfg, "training.base_lr")
    steps = list(ruled(cfg, "training.lr_steps"))
    gamma = ruled(cfg, "training.lr_gamma")
    patience = ruled(cfg, "training.patience")

    def lr_after(k):            # MultiStepLR after k scheduler steps
        return base * gamma ** sum(1 for m in steps if m <= k)

    plateau_committed = committed_plateau()
    inventory, per_epoch, selection, traces = [], [], [], {}

    for arm, seed, tag in TAGS:
        d = ROOT / "runs" / tag
        ep_path, sm_path = d / "epochs.csv", d / "summary.json"
        log_path = ROOT / "runs" / f"log_{arm}_{seed}.txt"
        rows = list(csv.DictReader(open(ep_path, newline="")))
        sm = json.loads(sm_path.read_text())

        # ---- A1 inventory
        pts = sorted(p.name for p in d.glob("*.pt"))
        other = sorted(p.name for p in d.iterdir()
                       if p.name not in ("best.pt", "epochs.csv",
                                         "summary.json", "val_scores.npz"))
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        check(f"{tag} best.pt epoch", ck["epoch"] == sm["best_epoch"],
              f"{ck['epoch']} vs {sm['best_epoch']}")
        check(f"{tag} best.pt subset_ap",
              ck["subset_ap"] == sm["best_subset_ap"],
              f"{ck['subset_ap']!r} vs {sm['best_subset_ap']!r}")
        inventory.append([tag, "yes" if git_tracked(ep_path) else "NO",
                          "yes" if git_tracked(log_path) else "NO",
                          ", ".join(pts), ck["epoch"],
                          "yes" if git_tracked(d / "best.pt") else "no",
                          ", ".join(other) if other else "none"])

        # ---- console log agreement
        logged = {}
        for line in log_path.read_text().splitlines():
            m = EPOCH_LINE.match(line)
            if m:
                logged[int(m.group(1))] = (m.group(2), m.group(3))
        check(f"{tag} log epochs", sorted(logged) ==
              [int(r["epoch"]) for r in rows],
              f"{sorted(logged)} vs {[r['epoch'] for r in rows]}")

        # ---- A2 per epoch
        best_ap, best_ep, since = -1.0, -1, 0
        aps = []
        for r in rows:
            e = int(r["epoch"])
            ap, loss, lr = (float(r["subset_ap"]), float(r["train_loss"]),
                            float(r["lr"]))
            if e in logged:
                check(f"{tag} epoch {e} log loss",
                      f"{loss:.4f}" == logged[e][0],
                      f"{loss:.4f} vs {logged[e][0]}")
                check(f"{tag} epoch {e} log subset AP",
                      f"{ap:.4f}" == logged[e][1],
                      f"{ap:.4f} vs {logged[e][1]}")
            check(f"{tag} epoch {e} logged lr", abs(lr - lr_after(e)) <= 1e-15,
                  f"{lr!r} vs {lr_after(e)!r}")
            in_force = lr_after(e - 1)
            if ap > best_ap:
                best_ap, best_ep, since = ap, e, 0
            else:
                since += 1
            aps.append(ap)
            per_epoch.append([tag, arm, seed, e, repr(lr), repr(in_force),
                              r["train_loss"], r["subset_ap"], r["train_s"],
                              r["eval_s"]])
        check(f"{tag} replayed best epoch", best_ep == sm["best_epoch"],
              f"{best_ep} vs {sm['best_epoch']}")
        check(f"{tag} replayed best AP", best_ap == sm["best_subset_ap"],
              f"{best_ap!r} vs {sm['best_subset_ap']!r}")
        check(f"{tag} epochs run", len(rows) == sm["epochs_run"],
              f"{len(rows)} vs {sm['epochs_run']}")
        check(f"{tag} stopped on patience",
              (since >= patience) == sm["stopped_early"],
              f"since {since}, stopped_early {sm['stopped_early']}")

        # ---- A3 selection against the rest
        sel = sm["best_subset_ap"]
        others = [a for i, a in enumerate(aps, 1) if i != sm["best_epoch"]]
        tail = aps[-5:]
        psd = st.stdev(tail)
        check(f"{tag} plateau spread",
              f"{psd:.4f}" == plateau_committed.get(tag),
              f"{psd:.4f} vs {plateau_committed.get(tag)}")
        selection.append([tag, arm, seed, sm["best_epoch"],
                          sm["epochs_run"], repr(sel),
                          repr(st.mean(others)), repr(max(others)),
                          repr(sel - st.mean(others)),
                          repr(sel - max(others)), repr(psd)])
        traces[tag] = {"epochs": [int(r["epoch"]) for r in rows],
                       "ap": aps,
                       "loss": [float(r["train_loss"]) for r in rows],
                       "best": sm["best_epoch"]}

    if failures:
        print("FAIL recomputed figures disagree with committed ones:")
        for f in failures:
            print("  " + f)
        sys.exit(1)

    with open(OUT / "epoch_traces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "arm", "seed", "epoch", "lr_logged",
                    "lr_in_force", "train_loss", "subset_ap", "train_s",
                    "eval_s"])
        w.writerows(per_epoch)
    with open(OUT / "epoch_traces_selection.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "arm", "seed", "selected_epoch", "epochs_run",
                    "selected_subset_ap", "mean_other_epochs",
                    "max_other_epochs", "margin_over_mean",
                    "margin_over_max", "plateau_spread_last5_sd"])
        w.writerows(selection)

    # ---- A4 figure
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True,
                             sharey="row")
    colours = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    xmax = 21
    for j, arm in enumerate(ARMS):
        for row, key, lab in ((0, "ap", "subset AP"),
                              (1, "loss", "training loss")):
            ax = axes[row, j]
            for s in SEEDS:
                tr = traces[f"{arm}_seed{s}"]
                ax.plot(tr["epochs"], tr[key], "-o", ms=2.5, lw=1,
                        color=colours[s], label=f"seed {s}")
                i = tr["epochs"].index(tr["best"])
                ax.plot([tr["best"]], [tr[key][i]], marker="*", ms=11,
                        mfc="none", mec=colours[s], mew=1.2, ls="none")
            for x in steps:
                ax.axvline(x, color="0.5", lw=0.8, ls="--")
            ax.set_xlim(0.5, xmax - 0.5)
            ax.set_xticks([1, 5, 10, 15, 20])
            if row == 0:
                ax.set_title(f"Arm {ARM_NO[arm]} ({arm})")
            else:
                ax.set_yscale("log")
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel(lab)
    axes[0, 0].plot([], [], marker="*", ms=9, mfc="none", mec="k",
                    ls="none", label="selected epoch")
    axes[0, 0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "epoch_traces.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / "epoch_traces.png", dpi=200)

    # ---- report tables (markdown fragments; prose lives in the .md)
    L = ["## A1. Inventory\n\n" + md_table(
        ["run", "epochs.csv committed", "console log committed",
         "checkpoint files on disk", "epoch stored in best.pt",
         "best.pt committed", "other files beyond epochs.csv, summary.json, "
         "val_scores.npz and best.pt"], inventory, n_text=7)]
    L.append("## A3. Selected epoch against all other epochs\n\n" + md_table(
        ["run", "selected epoch", "epochs run", "selected subset AP",
         "mean, other epochs", "max, other epochs", "margin over mean",
         "margin over max", "plateau spread",
         "margin over max below plateau spread"],
        [[f"Arm {ARM_NO[r[1]]} ({r[1]}) seed {r[2]}", r[3], r[4],
          f"{float(r[5]):.4f}", f"{float(r[6]):.4f}", f"{float(r[7]):.4f}",
          f"{float(r[8]):+.4f}", f"{float(r[9]):+.4f}",
          f"{float(r[10]):.4f}",
          "yes" if float(r[9]) < float(r[10]) else "no"]
         for r in selection]))
    n_below = sum(float(r[9]) < float(r[10]) for r in selection)
    n_after = sum(r[4] - r[3] == patience for r in selection)
    L.append(f"Margin over max below plateau spread: {n_below} of "
             f"{len(selection)} runs. Runs whose last five epochs are "
             f"exactly the five after the selected epoch: {n_after} of "
             f"{len(selection)}. Selected epoch 1: "
             f"{sum(r[3] == 1 for r in selection)} of {len(selection)}.")
    reduced = []
    for arm, seed, tag in TAGS:
        eps = [r[3] for r in per_epoch
               if r[0] == tag and float(r[5]) < base * (1 - 1e-9)]
        logged = [r[3] for r in per_epoch
                  if r[0] == tag and float(r[4]) < base * (1 - 1e-9)]
        best = next(x[3] for x in selection if x[0] == tag)
        reduced.append([tag, best, len(eps),
                        ", ".join(map(str, eps)) if eps else "none",
                        ", ".join(map(str, logged)) if logged else "none"])
    L.append("## Epochs trained below the base learning rate\n\n" + md_table(
        ["run", "selected epoch", "epochs trained at a reduced rate",
         "which epochs", "rows whose logged lr is reduced"], reduced,
        n_text=1))
    blocks = []
    for arm, seed, tag in TAGS:
        rows = [r for r in per_epoch if r[0] == tag]
        blocks.append(f"### Arm {ARM_NO[arm]} ({arm}) seed {seed}\n\n"
                      + md_table(["epoch", "subset AP", "training loss",
                                  "lr in force", "lr logged"],
                                 [[r[3], f"{float(r[7]):.4f}",
                                   f"{float(r[6]):.6f}",
                                   f"{float(r[5]):.0e}",
                                   f"{float(r[4]):.0e}"] for r in rows]))
    L.append("## A2. Per epoch\n\n" + "\n\n".join(blocks))
    text = "\n\n".join(L) + "\n"
    (OUT / "epoch_traces.log").write_text(text)
    print(text)
    print("OK every per-epoch figure agrees with its console log, the "
          "selection replays, and the plateau spread reproduces")


if __name__ == "__main__":
    main()
