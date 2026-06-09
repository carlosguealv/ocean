#!/usr/bin/env python3
"""How significant is the OCEAN->IPIP transfer for Carlos, on the fair (linear) metric?
All from saved p_chosen; unit of analysis = replicate (independent bootstrap of OCEAN
questions + seed). Several complementary tests."""
import glob, os
import numpy as np, pandas as pd
from scipy import stats

PA = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
it = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(PA, "items_shard*.csv"))],
               ignore_index=True).drop_duplicates(subset=["person", "n", "b", "item_id"], keep="first")
c = it[it["person"] == "Carlos_Guerrero"].copy()
c["lin"] = c["p_chosen_dpo"] - c["p_chosen_base"]

# per-replicate linear PA (mean over the 50 items)
rep = c.groupby(["n", "b"])["lin"].mean().reset_index()

# ---- A) single-cell test at n=100 (10 independent reps) ----
x = rep[rep["n"] == 100]["lin"].values
t, p2 = stats.ttest_1samp(x, 0.0)
p1 = p2 / 2 if t > 0 else 1 - p2 / 2
d = x.mean() / x.std(ddof=1)            # Cohen's d (one-sample)
ci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
print("A) n=100, 10 reps, one-sample t-test (linPA > 0)")
print(f"   mean={x.mean():+.4f}  sd={x.std(ddof=1):.4f}  t(9)={t:.2f}  one-sided p={p1:.2e}")
print(f"   Cohen's d={d:.2f}  95% CI=[{ci[0]:+.4f},{ci[1]:+.4f}]")

# ---- B) across the whole sweep: how many n clear thresholds ----
ps = []
for n, g in rep.groupby("n"):
    v = g["lin"].values
    tt, pp2 = stats.ttest_1samp(v, 0.0)
    ps.append((n, pp2 / 2 if tt > 0 else 1 - pp2 / 2))
ps = pd.DataFrame(ps, columns=["n", "p"])
print("\nB) sweep-wide (per-n one-sided t-tests, 100 values of n)")
print(f"   p<.05      : {(ps['p']<.05).sum()}/100")
print(f"   p<.01      : {(ps['p']<.01).sum()}/100")
print(f"   Bonferroni p<.05/100=5e-4 : {(ps['p']<5e-4).sum()}/100")
print(f"   min p={ps['p'].min():.2e}   median p={ps['p'].median():.2e}")

# ---- C) dose-response: does linPA grow with n? (strongest aggregate evidence) ----
lr = stats.linregress(rep["n"], rep["lin"])          # over all 1000 reps
mean_by_n = rep.groupby("n")["lin"].mean()
rho, prho = stats.spearmanr(mean_by_n.index, mean_by_n.values)
print("\nC) dose-response (transfer grows with training amount)")
print(f"   OLS slope of linPA on n: {lr.slope:.2e} per question, p={lr.pvalue:.2e}, r={lr.rvalue:.3f}")
print(f"   Spearman(mean linPA, n): rho={rho:.3f}, p={prho:.2e}")

# ---- D) item-level structure at n=100: is it broad or magnitude-driven? ----
n100 = c[c["n"] == 100]
per_item = n100.groupby("item_id").agg(pb=("p_chosen_base", "mean"),
                                       pd_=("p_chosen_dpo", "mean")).reset_index()
diff = per_item["pd_"] - per_item["pb"]
up = (diff > 0).sum(); tot = len(diff)
binom = stats.binomtest(up, tot, 0.5, alternative="greater").pvalue
w_stat, w_p = stats.wilcoxon(per_item["pd_"], per_item["pb"], alternative="greater")
print("\nD) item-level at n=100 (50 items, averaged over reps)")
print(f"   items improved: {up}/{tot}  -> sign test p={binom:.3f}")
print(f"   Wilcoxon signed-rank (dpo>base) p={w_p:.2e}   (sensitive to magnitude, not just count)")
print(f"   mean improved item: {diff[diff>0].mean():+.4f}   mean worsened item: {diff[diff<0].mean():+.4f}")
