#!/usr/bin/env python3
"""Fairer re-scoring of the existing IPIP-PA experiment (no GPU, no retrain).

Same DPO models, scored from the saved p_chosen = P_model(person's actual rating).
We replace the tail-dominated log/one-hot PA with bounded, symmetric measures:

  linear PA   = mean_i ( p_dpo_i - p_base_i )         (probability mass on the rating)
  median logPA= median_i log(p_dpo_i / p_base_i)      (robust version of the old metric)
  %items up   = fraction of items where dpo raised P(rating)

Random-chance P(rating) for a 5-way item = 0.20; that's the reference floor.
Significance: one-sided one-sample t-test that per-rep linear PA > 0 across the 10 reps.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PA = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
EPS = 1e-12
CHANCE = 0.20

it = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(PA, "items_shard*.csv"))],
               ignore_index=True).drop_duplicates(subset=["person", "n", "b", "item_id"], keep="first")
it["lin"] = it["p_chosen_dpo"] - it["p_chosen_base"]
it["log"] = np.log(it["p_chosen_dpo"].clip(lower=EPS) / it["p_chosen_base"].clip(lower=EPS))

# per replicate (mean over the 50 items) -> then aggregate over the 10 reps
rep = it.groupby(["person", "n", "b"]).agg(lin=("lin", "mean"), log=("log", "mean")).reset_index()

def agg(g):
    person, n = g.name
    lin = g["lin"].values
    lo, hi = np.percentile(lin, [2.5, 97.5]) if len(lin) > 1 else (lin[0], lin[0])
    t, p_two = stats.ttest_1samp(lin, 0.0) if len(lin) > 1 and lin.std() > 0 else (0.0, 1.0)
    p_one = p_two / 2 if t > 0 else 1 - p_two / 2          # one-sided: linPA > 0
    items = it[(it["person"] == person) & (it["n"] == n)]
    return pd.Series({
        "reps": len(lin),
        "lin_pa_mean": lin.mean(), "lin_pa_lo": lo, "lin_pa_hi": hi,
        "p_base": items["p_chosen_base"].mean(), "p_dpo": items["p_chosen_dpo"].mean(),
        "log_pa_mean": g["log"].mean(), "log_pa_median": items["log"].median(),
        "pct_items_up": (items["p_chosen_dpo"] > items["p_chosen_base"]).mean() * 100,
        "t_stat": t, "p_one_sided": p_one,
    })

summ = rep.groupby(["person", "n"]).apply(agg).reset_index().sort_values(["person", "n"])
summ.to_csv(os.path.join(PA, "pa_fair_summary.csv"), index=False)
print("wrote", os.path.join(PA, "pa_fair_summary.csv"))

people = sorted(summ["person"].unique())

# ---- Figure 1: fair (linear) PA curves, log overlaid for contrast ----
fig, axes = plt.subplots(len(people), 1, figsize=(11, 4.2 * len(people)), squeeze=False)
for r, person in enumerate(people):
    ax = axes[r][0]
    d = summ[summ["person"] == person]
    ax.plot(d["n"], d["lin_pa_mean"], color="C0", lw=1.8, label="linear PA = Δ P(rating)  (fair)")
    ax.fill_between(d["n"], d["lin_pa_lo"], d["lin_pa_hi"], color="C0", alpha=0.18)
    sig = d[d["p_one_sided"] < 0.05]
    ax.scatter(sig["n"], sig["lin_pa_mean"], color="C0", s=18, zorder=5,
               label="linPA>0 sig. (p<.05)")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax2 = ax.twinx()
    ax2.plot(d["n"], d["log_pa_mean"], color="C3", lw=1.0, alpha=0.55, label="old log/one-hot PA (mean)")
    ax2.plot(d["n"], d["log_pa_median"], color="C1", lw=1.0, ls=":", alpha=0.8, label="log PA (median, robust)")
    ax2.axhline(0, color="C3", lw=0.5, ls=":", alpha=0.4)
    ax2.set_ylabel("log PA (red=mean, orange=median)", color="C3")
    ax.set_title(f"{person} — fair IPIP PA vs # OCEAN DPO questions  (P(rating) base={d['p_base'].iloc[0]:.3f}, chance={CHANCE})")
    ax.set_xlabel("n (OCEAN DPO questions)")
    ax.set_ylabel("linear PA  (>0 = more mass on rating)", color="C0")
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="upper left")
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(os.path.join(PA, "pa_fair_curves.png"), dpi=130)
print("wrote", os.path.join(PA, "pa_fair_curves.png"))

# ---- digest ----
print("\n=== fair-score digest (n=100) ===")
for person in people:
    d = summ[summ["person"] == person]
    row = d[d["n"] == 100].iloc[0]
    nsig = (d["p_one_sided"] < 0.05).sum()
    print(f"\n{person}  (base P(rating)={row['p_base']:.3f}, chance=0.20)")
    print(f"  linear PA(n=100) = {row['lin_pa_mean']:+.4f}  [{row['lin_pa_lo']:+.4f},{row['lin_pa_hi']:+.4f}]  "
          f"P(rating) {row['p_base']:.3f}->{row['p_dpo']:.3f}")
    print(f"  median log PA(n=100) = {row['log_pa_median']:+.4f}   (old mean log PA = {row['log_pa_mean']:+.3f})")
    print(f"  %items improved(n=100) = {row['pct_items_up']:.0f}%")
    print(f"  n with linPA significantly >0 (p<.05): {nsig}/100")
