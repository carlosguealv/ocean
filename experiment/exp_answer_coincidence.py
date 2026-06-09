#!/usr/bin/env python3
"""Do the model's actual IPIP answers coincide with the person's?

The model's "answer" to an IPIP statement = argmax over its 1..5 digit
distribution (the rating it would most likely emit). We compare base-model and
DPO-model answers against the person's real rating, exact and within +/-1
(ordinal), using the full distributions logged by exp3_dpo_sharpening.py.
"""
import os
import numpy as np
import pandas as pd

PA_DIR = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
df = pd.read_csv(os.path.join(PA_DIR, "exp3", "exp3_per_item.csv"))

df["base_exact"] = (df["base_argmax"] == df["rating"]).astype(int)
df["dpo_exact"] = (df["dpo_argmax"] == df["rating"]).astype(int)
df["base_within1"] = (df["base_argmax"] - df["rating"]).abs() <= 1
df["dpo_within1"] = (df["dpo_argmax"] - df["rating"]).abs() <= 1
df["base_mae"] = (df["base_argmax"] - df["rating"]).abs()
df["dpo_mae"] = (df["dpo_argmax"] - df["rating"]).abs()

reps = df["b"].nunique()
print(f"=== Answer coincidence with IPIP  (argmax rating; reps/cell={reps}) ===")
g = (df.groupby(["person", "n"]).agg(
        base_exact=("base_exact", lambda s: 100 * s.mean()),
        dpo_exact=("dpo_exact", lambda s: 100 * s.mean()),
        base_w1=("base_within1", lambda s: 100 * s.mean()),
        dpo_w1=("dpo_within1", lambda s: 100 * s.mean()),
        base_mae=("base_mae", "mean"), dpo_mae=("dpo_mae", "mean"),
     ).reset_index())
print("  (% of 50 IPIP items the model answers exactly / within +/-1; chance exact=20%)\n")
with pd.option_context("display.width", 200):
    print(g.round(1).to_string(index=False))

# per-item answer table at the largest n (most-trained model)
nmax = df["n"].max()
print(f"\n=== Per-item answers at n={nmax} (first rep) — rating vs base vs DPO ===")
top = df[(df["n"] == nmax) & (df["b"] == df["b"].min())]
for name, d in top.groupby("person"):
    d = d.sort_values("item_id")
    match = (d["dpo_argmax"] == d["rating"]).sum()
    print(f"\n{name}: DPO matched {match}/{len(d)} exactly")
    line = "  " + "  ".join(f"i{int(r.item_id)}:{int(r.rating)}/{int(r.base_argmax)}/{int(r.dpo_argmax)}"
                            + ("*" if r.dpo_argmax == r.rating else "")
                            for r in d.itertuples())
    print(line)
print("\nlegend: item:person/base/DPO   (* = DPO answer matches the person)")
