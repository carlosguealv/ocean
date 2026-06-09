#!/usr/bin/env python3
"""Is the negative IPIP PA an artifact of the log/one-hot (KL) metric?

We compare, per (person, n), two ways of scoring the SAME saved probabilities
p_chosen = P_model(person's actual rating):

  log  PA  (what we used) = mean_i  log(p_dpo_i / p_base_i)   -- unbounded-below, tail-driven
  linear  PA              = mean_i  (p_dpo_i - p_base_i)      -- bounded, symmetric

Plus diagnostics that separate "model puts less mass on the rating" (real)
from "a few items crushed to ~0 dominate the log mean" (artifact):
  - mean p_chosen base vs dpo
  - median log-PA vs mean log-PA
  - fraction of items where dpo IMPROVED p_chosen
  - contribution of the worst 10% of items to the mean log-PA
"""
import glob, os
import numpy as np
import pandas as pd

PA = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
EPS = 1e-12
frames = [pd.read_csv(f) for f in glob.glob(os.path.join(PA, "items_shard*.csv"))]
it = pd.concat(frames, ignore_index=True).drop_duplicates(
    subset=["person", "n", "b", "item_id"], keep="first")

it["pb"] = it["p_chosen_base"].clip(lower=EPS)
it["pd"] = it["p_chosen_dpo"].clip(lower=EPS)
it["logpa"] = np.log(it["pd"] / it["pb"])     # per-item log PA  (= our KL contribution, signed)
it["linpa"] = it["pd"] - it["pb"]             # per-item linear PA

def worst_decile_share(x):
    x = np.sort(x.values)                      # most negative first
    k = max(1, len(x) // 10)
    return x[:k].sum() / x.sum() if x.sum() != 0 else np.nan

for person in sorted(it["person"].unique()):
    print(f"\n================  {person}  ================")
    print(f"{'n':>4} | {'p_base':>7} {'p_dpo':>7} | {'logPA_mean':>10} {'logPA_med':>9} | "
          f"{'linPA_mean':>10} | {'%items↑':>7} | {'worst10%share':>12}")
    sub = it[it["person"] == person]
    for n in [1, 5, 10, 25, 50, 100]:
        d = sub[sub["n"] == n]
        if d.empty:
            continue
        frac_up = (d["pd"] > d["pb"]).mean() * 100
        share = worst_decile_share(d["logpa"])
        print(f"{n:>4} | {d['pb'].mean():7.4f} {d['pd'].mean():7.4f} | "
              f"{d['logpa'].mean():10.4f} {d['logpa'].median():9.4f} | "
              f"{d['linpa'].mean():+10.4f} | {frac_up:6.1f}% | {share*100:11.1f}%")

print("\nReading guide:")
print("  If logPA_mean is strongly negative but linPA_mean ~0/positive, p_base~p_dpo,")
print("  median logPA ~0, and the worst 10% of items account for most of logPA_mean,")
print("  then the negative is a log/one-hot tail artifact -- not the model putting")
print("  less mass on the person's ratings.")
