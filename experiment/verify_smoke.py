#!/usr/bin/env python3
"""Smoke-test checker for run_pa_full.py output.

Validates the new schema before the full sweep launches:
  * every per-item base/dpo distribution sums to ~1 and is finite,
  * argmax answers are in 1..5 and equal argmax of the logged distribution,
  * E[r] equals sum_r r*P(r) and lies in [1,5],
  * person ratings are in 1..5,
  * run-row trait scores reproduce from the item rows (E[r]) and score_ipip (user),
  * base trait scores are "sane" (inside [1,5]),
  * the analysis can read the schema: compute one gap-vs-n point and render a
    mini trajectory plot to prove matplotlib + schema work.

Usage:  python verify_smoke.py --dir ../experiment_artifacts/pa_ipip_full_smoke
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pa_ipip_lib as IP
from data_ipip import score_ipip
import pa_lib as PA

RATINGS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
PCOLS = lambda pfx: [f"{pfx}_p{i}" for i in range(1, 6)]


def fail(msg):
    print(f"  FAIL: {msg}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)

    items = pd.concat([pd.read_csv(p) for p in sorted(d.glob("items_shard*.csv"))],
                      ignore_index=True)
    runs = pd.concat([pd.read_csv(p) for p in sorted(d.glob("runs_shard*.csv"))],
                     ignore_index=True)
    print(f"loaded {len(items)} item rows, {len(runs)} run rows "
          f"from {[p.name for p in sorted(d.glob('*shard*.csv'))]}")

    # ---- distributions sum to 1, finite ----
    for pfx in ("base", "dpo"):
        s = items[PCOLS(pfx)].sum(axis=1).to_numpy()
        if not np.all(np.isfinite(items[PCOLS(pfx)].to_numpy())):
            fail(f"{pfx} distributions contain non-finite values")
        if np.max(np.abs(s - 1.0)) > 1e-3:
            fail(f"{pfx} distributions do not sum to 1 (max dev {np.max(np.abs(s-1)):.2e})")
        print(f"  OK: {pfx} P1..P5 sum to 1 (max dev {np.max(np.abs(s-1)):.2e})")

    # ---- answers present, in 1..5, equal argmax of the logged dist ----
    for pfx in ("base", "dpo"):
        ans = items[f"{pfx}_ans"].to_numpy()
        if not np.all((ans >= 1) & (ans <= 5)):
            fail(f"{pfx}_ans out of range 1..5")
        recomputed = items[PCOLS(pfx)].to_numpy().argmax(axis=1) + 1
        if not np.array_equal(ans, recomputed):
            fail(f"{pfx}_ans != argmax of logged distribution")
        print(f"  OK: {pfx}_ans present, in 1..5, equals argmax of dist")

    # ---- E[r] == sum r*P(r), in [1,5] ----
    for pfx in ("base", "dpo"):
        er = items[f"{pfx}_Er"].to_numpy()
        recomputed = items[PCOLS(pfx)].to_numpy() @ RATINGS
        if np.max(np.abs(er - recomputed)) > 1e-3:
            fail(f"{pfx}_Er != sum_r r*P(r)")
        if not np.all((er >= 1 - 1e-6) & (er <= 5 + 1e-6)):
            fail(f"{pfx}_Er out of [1,5]")
        print(f"  OK: {pfx}_Er matches sum_r r*P(r), in [1,5]")

    # ---- ratings 1..5, sign/trait consistent with the library ----
    if not items["rating"].between(1, 5).all():
        fail("person rating out of 1..5")
    bad = items[items["trait"] != items["item_id"].map(IP.ITEM_TRAIT)]
    if len(bad):
        fail("logged trait disagrees with IP.ITEM_TRAIT")
    print("  OK: ratings in 1..5; trait/sign consistent with pa_ipip_lib")

    # ---- run-row trait scores reproduce from item rows + score_ipip ----
    for (person, n, b), g in items.groupby(["person", "n", "b"]):
        keyed = {k: [] for k in IP.TRAIT_KEYS}
        for r in g.itertuples():
            keyed[r.trait].append(r.dpo_Er if r.sign > 0 else 6 - r.dpo_Er)
        rr = runs[(runs.person == person) & (runs.n == n) & (runs.b == b)].iloc[0]
        for k in IP.TRAIT_KEYS:
            recomputed = float(np.mean(keyed[k]))
            if abs(recomputed - rr[f"dpo_er_{k}"]) > 1e-3:
                fail(f"run-row dpo_er_{k} != recomputed from items for {person} n={n} b={b}")
        # user score must match score_ipip on the real answers
        ip = IP.load_ipip_person(person)
        actual = {kk: v["average"] for kk, v in score_ipip(ip.answers).items()}
        for k in IP.TRAIT_KEYS:
            if abs(actual[k] - rr[f"user_{k}"]) > 1e-6:
                fail(f"run-row user_{k} != score_ipip for {person}")
    print("  OK: run-row trait scores reproduce from items (E[r]) and score_ipip (user)")

    # ---- base trait scores sane (inside 1..5) ----
    base_cols = [c for c in runs.columns if c.startswith("base_er_")]
    bvals = runs[base_cols].to_numpy()
    if not np.all((bvals >= 1) & (bvals <= 5)):
        fail("base E[r] trait scores outside 1..5")
    print(f"  OK: base E[r] trait scores in 1..5  "
          + ", ".join(f"{c.replace('base_er_','')}={runs[c].iloc[0]:.2f}" for c in base_cols))

    # ---- analysis schema check: one gap-vs-n point + mini plot ----
    runs["gap_O"] = runs["dpo_er_intellect_imagination"] - runs["user_intellect_imagination"]
    pt = runs.groupby(["person", "n"])["gap_O"].mean()
    fig, ax = plt.subplots(figsize=(4, 3))
    for person, gp in runs.groupby("person"):
        gg = gp.groupby("n")["dpo_er_intellect_imagination"].mean()
        ax.plot(gg.index, gg.values, marker="o", label=person)
    ax.set_xlabel("n"); ax.set_ylabel("Openness E[r]"); ax.legend(fontsize=6)
    out = d / "smoke_schema_plot.png"
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)
    print(f"  OK: analysis read schema; wrote {out} (Openness gap pts: {len(pt)})")

    print("\nSMOKE OK")


if __name__ == "__main__":
    main()
