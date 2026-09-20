"""
FID over training for ReDiF and the baselines (long-horizon study).

Reads the metrics_student_epXXXX_*.json files that eval_imagenet_edm.py writes next to each
snapshot, and draws
    left : FID vs training epoch
    right: FID vs cumulative training PFLOPs (read from each run's log.jsonl)
with the shared epoch-0 point (untrained 8-step student) and the 256-step teacher as a reference.

Outputs in --root: fid_curves.png, fid_curves.pdf, fid_curves.csv
"""

import argparse
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"redif": "ReDiF (ours)", "progressive": "Progressive", "consistency": "Consistency",
          "dmd2": "DMD2", "sida": "SiDA"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--num_images", type=int, default=10000)
    p.add_argument("--ref", default="real")
    p.add_argument("--split", default="held_out")
    p.add_argument("--metric", default="FID_student",
                   help="Any scalar key of the metrics json (e.g. recall, class_acc_student).")
    p.add_argument("--methods", nargs="+",
                   default=["redif", "progressive", "consistency", "dmd2", "sida"])
    return p.parse_args()


def read_metrics(directory, a):
    pat = os.path.join(directory, f"metrics_student_ep*_steps{a.steps}_eta0_n{a.num_images}"
                                  f"_{a.ref}_{a.split}.json")
    out = {}
    for f in glob.glob(pat):
        ep = int(re.search(r"student_ep(\d+)_", os.path.basename(f)).group(1))
        out[ep] = json.load(open(f))
    return out


def read_pflops(directory):
    """epochs completed -> cumulative PFLOPs, from the training log."""
    path = os.path.join(directory, "log.jsonl")
    table = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("pflops") is not None and "epoch" in r:
                table[int(r["epoch"]) + 1] = float(r["pflops"])
    return table


def main():
    a = parse_args()
    init = read_metrics(os.path.join(a.root, "_init"), a).get(0)
    rows, teacher_fids = [], []
    if init is not None:
        teacher_fids.append(init.get("FID_teacher"))

    fig, (ax_e, ax_f) = plt.subplots(1, 2, figsize=(12, 4.4))
    for m in a.methods:
        d = os.path.join(a.root, m, f"steps{a.steps}")
        met, fl = read_metrics(d, a), read_pflops(d)
        if not met:
            print(f"[warn] no metrics for {m} in {d}")
            continue
        eps = sorted(met)
        ys = [met[e][a.metric] for e in eps]
        teacher_fids += [met[e].get("FID_teacher") for e in eps]
        for e, y in zip(eps, ys):
            rows.append({"method": m, "epochs": e, "pflops": fl.get(e), a.metric: y})

        xs_e, ys_e = eps, ys
        if init is not None:
            xs_e, ys_e = [0] + eps, [init[a.metric]] + ys
        is_ours = m == "redif"
        style = dict(marker="o", ms=4, lw=2.4 if is_ours else 1.5, zorder=3 if is_ours else 2,
                     label=LABELS.get(m, m))
        line, = ax_e.plot(xs_e, ys_e, **style)

        pts = [(fl[e], y) for e, y in zip(eps, ys) if e in fl]
        if pts:
            if init is not None:
                pts = [(0.0, init[a.metric])] + pts
            ax_f.plot(*zip(*pts), color=line.get_color(), **style)
        else:
            print(f"[warn] {m}: no pflops in log.jsonl, left out of the compute panel")

        best = min(zip(ys, eps)) if a.metric.startswith("FID") else max(zip(ys, eps))
        print(f"{m:<12} best {a.metric} {best[0]:.3f} at epoch {best[1]:>4} | "
              f"final {ys[-1]:.3f} at epoch {eps[-1]}")

    tf = [t for t in teacher_fids if t is not None]
    for ax in (ax_e, ax_f):
        if tf and a.metric == "FID_student":
            ax.axhline(sum(tf) / len(tf), ls="--", c="gray", lw=1, label="Teacher (256 Heun)")
        ax.set_ylabel(a.metric.replace("_student", "") + f" ({a.num_images // 1000}k, {a.ref})")
        ax.grid(alpha=0.3)
    ax_e.set_xlabel("Training epoch")
    ax_f.set_xlabel("Training compute (PFLOPs)")
    ax_e.set_title(f"{a.steps}-step students: {a.metric} over training")
    ax_f.set_title("Same, against training compute")
    ax_e.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.root, f"fid_curves.{ext}"), dpi=200)

    with open(os.path.join(a.root, "fid_curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "epochs", "pflops", a.metric])
        w.writeheader()
        if init is not None:
            w.writerow({"method": "init", "epochs": 0, "pflops": 0.0, a.metric: init[a.metric]})
        w.writerows(rows)
    print(f"[done] {os.path.join(a.root, 'fid_curves.png')} (+ .pdf, .csv)")


if __name__ == "__main__":
    main()