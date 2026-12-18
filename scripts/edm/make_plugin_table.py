#!/usr/bin/env python3
"""
Emit the LaTeX body of `tab:plugin_results`, aggregating over seeds.

Reads the metrics files that eval_imagenet_edm.py actually writes
(`metrics_*.json`, keys FID_student / paired_clip / precision / ...), groups the runs by
(method, arm), and reports mean +- sample standard deviation across seeds.

    python make_plugin_table.py --baseline-root ./edm_baseline_logs \
                                --plugin-root  ./edm_plugin_logs
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

# (row label, baseline run-name prefix, plugin run-name prefix)
PAIRS = [
    (r"Progressive Distillation~\citep{salimans2022progressive}", "progressive", "pd-rl"),
    (r"Consistency Distillation~\citep{song2023consistency}",     "consistency", "cd-rl"),
    (r"DMD2~\citep{yin2024IDMD}",                                 "dmd2",        "dmd2-rl"),
]

# display label -> key in the metrics json, and the number of decimals
COLUMNS = [
    ("P",      "precision",    4),
    ("R",      "recall",       4),
    ("D",      "density",      4),
    ("C",      "coverage",     4),
    ("FID",    "FID_student",  2),
    ("CLIP-T", "paired_clip",  4),
]


def mean_std(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0, 1
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(var), len(xs)


def collect(root: str, prefix: str, metrics_glob: str):
    """All metrics dicts for runs whose directory name starts with `prefix`."""
    out = []
    for run_dir in sorted(glob.glob(os.path.join(root, prefix + "*", "steps*"))):
        for mf in sorted(glob.glob(os.path.join(run_dir, metrics_glob))):
            try:
                with open(mf) as f:
                    d = json.load(f)
            except Exception as e:                                   # noqa: BLE001
                print(f"% [warn] unreadable {mf}: {e}")
                continue
            seed = re.search(r"seed(\d+)", run_dir)
            d["_seed"] = seed.group(1) if seed else "?"
            lr = re.search(r"_lr([0-9.eE+-]+?)_", run_dir)
            d["_lr"] = lr.group(1) if lr else "?"
            d["_dir"] = run_dir
            out.append(d)
    # one metrics file per seed; if a run was evaluated twice, keep the newest
    by_seed = {}
    for d in out:
        by_seed.setdefault(d["_seed"], d)
    return list(by_seed.values())


def fmt_cell(rows, key, nd):
    mu, sd, n = mean_std([r.get(key) for r in rows])
    if mu is None:
        return "--"
    if n < 2:
        return f"{mu:.{nd}f}"
    return f"${mu:.{nd}f} \\pm {sd:.{nd}f}$"


def render(label, rows, indent=""):
    if not rows:
        cells = ["--"] * len(COLUMNS)
        n = 0
    else:
        cells = [fmt_cell(rows, k, nd) for _, k, nd in COLUMNS]
        n = len(rows)
    return f"{indent}{label} & {n} & " + " & ".join(cells) + r" \\"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-root", default="./edm_baseline_logs")
    ap.add_argument("--plugin-root", default="./edm_plugin_logs")
    ap.add_argument("--metrics-glob", default="metrics*.json",
                    help="narrow this to pin one evaluation protocol, e.g. "
                         "'metrics_best_steps8_eta0_n50000_real*.json'")
    args = ap.parse_args()

    print("% --- generated rows for tab:plugin_results ---")
    print(r"% columns: Method & n & " + " & ".join(c[0] for c in COLUMNS))
    missing, lrs, seed_mismatch = [], [], []
    for i, (label, bp, pp) in enumerate(PAIRS):
        if i:
            print(r"\midrule")
        base = collect(args.baseline_root, bp, args.metrics_glob)
        plug = collect(args.plugin_root, pp, args.metrics_glob)
        print(render(label, base))
        print(render(r"+ RL (ours)", plug, indent="\\quad "))
        for name, rows in ((bp, base), (pp, plug)):
            if len(rows) < 3:
                missing.append(f"{name}: {len(rows)}/3 seeds")
            if rows:
                lrs.append(f"{name}: lr={sorted({r['_lr'] for r in rows})}")
        sb, sp = {r["_seed"] for r in base}, {r["_seed"] for r in plug}
        if base and plug and sb != sp:
            seed_mismatch.append(f"{bp} seeds {sorted(sb)} vs {pp} seeds {sorted(sp)}")

    print("\n% learning rate per arm -- quote these in app:baseline_lr; the two arms of a pair")
    print("% are NOT run at the same lr, and the caption must say so:")
    for l in lrs:
        print(f"%   {l}")

    if seed_mismatch:
        print("\n% [warn] a pair's two arms did not use the same seeds; the comparison is unpaired:")
        for m in seed_mismatch:
            print(f"%   {m}")

    if missing:
        print("\n% [warn] arms with fewer than 3 seeds -- do not quote these as means:")
        for m in missing:
            print(f"%   {m}")


if __name__ == "__main__":
    main()
