#!/usr/bin/env python3
"""Per-trait IPIP PA from the items CSVs.

For each IPIP item we already logged p_chosen = P_model(person's actual rating)
under base and dpo. The per-item KL contribution is -log(p_chosen); grouping
those by the item's Big-Five trait gives a per-trait KL, and
    PA_trait = KL(base) - KL(dpo)   (positive => dpo moved toward the person).

This is purely a re-aggregation of existing results -- no model is run.
"""
import glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PA = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
EPS = 1e-12
TRAITS = ["intellect_imagination", "conscientiousness", "extraversion",
          "agreeableness", "emotional_stability"]
LABEL = {"intellect_imagination": "Openness/Intellect", "conscientiousness": "Conscientiousness",
         "extraversion": "Extraversion", "agreeableness": "Agreeableness",
         "emotional_stability": "Emotional Stability"}

frames = [pd.read_csv(f) for f in glob.glob(os.path.join(PA, "items_shard*.csv"))]
items = pd.concat(frames, ignore_index=True)
items = items.drop_duplicates(subset=["person", "n", "b", "item_id"], keep="first")

# per-item KL contribution
items["kl_base"] = -np.log(items["p_chosen_base"].clip(lower=EPS))
items["kl_dpo"]  = -np.log(items["p_chosen_dpo"].clip(lower=EPS))

# Step 1: mean over the 10 items of a trait, within each replicate b -> per-(person,n,b,trait) KL
per_rep = (items.groupby(["person", "n", "b", "trait"])[["kl_base", "kl_dpo"]]
           .mean().reset_index())
per_rep["pa"] = per_rep["kl_base"] - per_rep["kl_dpo"]

# Step 2: aggregate over replicates -> mean + bootstrap-style 95% CI on PA
def agg(g):
    pa = g["pa"].values
    lo, hi = np.percentile(pa, [2.5, 97.5]) if len(pa) > 1 else (pa[0], pa[0])
    return pd.Series({"reps": len(pa), "kl_base": g["kl_base"].mean(),
                      "kl_dpo": g["kl_dpo"].mean(), "pa_mean": pa.mean(),
                      "pa_lo": lo, "pa_hi": hi})

summ = (per_rep.groupby(["person", "n", "trait"]).apply(agg).reset_index())
summ.to_csv(os.path.join(PA, "pa_per_trait_summary.csv"), index=False)

people = sorted(summ["person"].unique())
fig, axes = plt.subplots(len(people), 1, figsize=(11, 4.2 * len(people)), squeeze=False)
cmap = plt.get_cmap("tab10")
for r, person in enumerate(people):
    ax = axes[r][0]
    sub = summ[summ["person"] == person]
    for i, t in enumerate(TRAITS):
        d = sub[sub["trait"] == t].sort_values("n")
        if d.empty:
            continue
        c = cmap(i)
        ax.plot(d["n"], d["pa_mean"], color=c, lw=1.6, label=LABEL[t])
        ax.fill_between(d["n"], d["pa_lo"], d["pa_hi"], color=c, alpha=0.12)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_title(f"{person} — per-trait IPIP PA (KL_base − KL_dpo) vs # OCEAN DPO questions")
    ax.set_xlabel("n (OCEAN DPO questions, sampled with replacement)")
    ax.set_ylabel("PA per trait  (>0 = toward person)")
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    ax.grid(alpha=0.25)
fig.tight_layout()
out = os.path.join(PA, "pa_per_trait.png")
fig.savefig(out, dpi=130)
print("wrote", out)
print("wrote", os.path.join(PA, "pa_per_trait_summary.csv"))

# console digest: PA at low-n (n<=5 avg) and at n=100, per person/trait
print("\n=== per-trait PA digest ===")
for person in people:
    print(f"\n{person}")
    sub = summ[summ["person"] == person]
    for t in TRAITS:
        d = sub[sub["trait"] == t]
        lown = d[d["n"] <= 5]["pa_mean"].mean()
        n100 = d[d["n"] == 100]["pa_mean"]
        base = d["kl_base"].mean()
        n100v = n100.values[0] if len(n100) else float("nan")
        print(f"  {LABEL[t]:<20} base_KL={base:5.3f}  PA(n<=5)={lown:+.3f}  PA(n=100)={n100v:+.3f}")
