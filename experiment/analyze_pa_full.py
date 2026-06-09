#!/usr/bin/env python3
"""Analysis + plots for the full IPIP-only DPO sweep (run_pa_full.py output).

Reads the merged per-job (runs_shard*.csv) and per-item (items_shard*.csv) tables
and produces, per person:
  * the IPIP-50 trait-score trajectory vs n (E[r]-based), with 95% CI over reps,
    the person's actual score (dashed) and the base-model score marked,
  * convergence significance tests (no KL):
      - slope + p of gap=(model-user) regressed on n,
      - one-sample t-test that |gap| at n=100 < base |gap| (DPO closer than base),
      - KS-test of base vs DPO (n=100) per-item keyed-score distributions,
  * answer-coincidence (exact / within-1) base vs DPO across n,
  * 5 per-trait plots + 1 composite plot per person (12 total).

Usage:  python analyze_pa_full.py --dir ../experiment_artifacts/pa_ipip_full
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pa_ipip_lib as IP

RATINGS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
TRAITS = IP.TRAIT_KEYS  # extraversion, agreeableness, conscientiousness, emotional_stability, intellect_imagination
TRAIT_LABEL = {
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "conscientiousness": "Conscientiousness",
    "emotional_stability": "Emotional Stability",
    "intellect_imagination": "Openness (Intellect/Imagination)",
}
PCOLS = lambda pfx: [f"{pfx}_p{i}" for i in range(1, 6)]


def load_merged(d: Path):
    runs = pd.concat([pd.read_csv(p) for p in sorted(d.glob("runs_shard*.csv"))],
                     ignore_index=True)
    items = pd.concat([pd.read_csv(p) for p in sorted(d.glob("items_shard*.csv"))],
                      ignore_index=True)
    runs = runs.drop_duplicates(subset=["person", "n", "b"]).reset_index(drop=True)
    items = items.drop_duplicates(subset=["person", "n", "b", "item_id"]).reset_index(drop=True)
    runs = runs[runs["valid"] == 1].reset_index(drop=True)
    items = items[items["valid"] == 1].reset_index(drop=True)
    return runs, items


def ci95(vals):
    vals = np.asarray(vals, float)
    m = np.nanmean(vals)
    if len(vals) < 2:
        return m, m, m
    sem = np.nanstd(vals, ddof=1) / np.sqrt(len(vals))
    h = sem * stats.t.ppf(0.975, len(vals) - 1)
    return m, m - h, m + h


def trajectory(runs, person, trait, kind="er"):
    """Return (ns, mean, lo, hi) for the model's trait score vs n."""
    col = f"dpo_{kind}_{trait}"
    sub = runs[runs.person == person]
    ns, mean, lo, hi = [], [], [], []
    for n, g in sub.groupby("n"):
        m, l, h = ci95(g[col].to_numpy())
        ns.append(n); mean.append(m); lo.append(l); hi.append(h)
    order = np.argsort(ns)
    a = lambda x: np.asarray(x)[order]
    return a(ns), a(mean), a(lo), a(hi)


def significance(runs, items, people):
    rows = []
    for person in people:
        sub = runs[runs.person == person]
        for trait in TRAITS:
            user = sub[f"user_{trait}"].iloc[0]
            base = sub[f"base_er_{trait}"].iloc[0]
            base_gap = abs(base - user)

            # (1) slope of gap vs n, regressed over all per-rep points
            gap = sub[f"dpo_er_{trait}"] - user
            lr = stats.linregress(sub["n"].to_numpy(), gap.to_numpy())

            # (2) one-sample t-test: |gap| at n=100 < base |gap| ?
            top = sub[sub.n == sub.n.max()]
            absgap = (top[f"dpo_er_{trait}"] - user).abs().to_numpy()
            diff = absgap - base_gap  # <0 means DPO closer than base
            if len(diff) > 1 and np.std(diff) > 0:
                t_stat, p_two = stats.ttest_1samp(diff, 0.0)
                p_closer = p_two / 2 if t_stat < 0 else 1 - p_two / 2  # one-sided (closer)
            else:
                t_stat, p_closer = np.nan, np.nan

            # (3) KS-test: base vs DPO (n=100) per-item keyed-score distributions
            it = items[(items.person == person) & (items.n == items.n.max())]
            it = it[it.item_id.map(IP.ITEM_TRAIT) == trait]
            base_keyed = np.where(it["sign"] > 0, it["base_Er"], 6 - it["base_Er"]).astype(float)
            dpo_keyed = np.where(it["sign"] > 0, it["dpo_Er"], 6 - it["dpo_Er"]).astype(float)
            if len(base_keyed) and len(dpo_keyed):
                ks_stat, ks_p = stats.ks_2samp(base_keyed, dpo_keyed)
                ks_dir = float(np.mean(dpo_keyed) - np.mean(base_keyed))
            else:
                ks_stat, ks_p, ks_dir = np.nan, np.nan, np.nan

            dpo_top_mean = top[f"dpo_er_{trait}"].mean()
            rows.append(dict(
                person=person, trait=trait, user=round(user, 3), base=round(base, 3),
                base_gap=round(base_gap, 3),
                dpo_n100_mean=round(dpo_top_mean, 3),
                dpo_n100_gap=round(abs(dpo_top_mean - user), 3),
                slope=round(lr.slope, 5), slope_p=round(lr.pvalue, 4),
                closer_t=round(float(t_stat), 3) if np.isfinite(t_stat) else np.nan,
                closer_p=round(float(p_closer), 4) if np.isfinite(p_closer) else np.nan,
                ks_stat=round(float(ks_stat), 3), ks_p=round(float(ks_p), 4),
                ks_dir=round(float(ks_dir), 3),
            ))
    return pd.DataFrame(rows)


def verdict(r):
    """Label per trait/person: converge / diverge / flat (toward the person?)."""
    # closer at n=100 AND a significant negative gap-slope toward 0 = converge
    moving = r.slope_p < 0.05
    closer = (r.closer_p < 0.05) and (r.dpo_n100_gap < r.base_gap)
    # is the slope reducing |gap|? sign of gap at small n vs slope direction
    toward = (r.slope < 0 and r.user > r.base) or (r.slope > 0 and r.user < r.base)
    if closer or (moving and toward):
        return "converge"
    if moving and not toward:
        return "diverge"
    return "flat"


def answer_coincidence(items, people):
    df = items.copy()
    df["base_exact"] = (df.base_ans == df.rating).astype(int)
    df["dpo_exact"] = (df.dpo_ans == df.rating).astype(int)
    df["base_w1"] = ((df.base_ans - df.rating).abs() <= 1).astype(int)
    df["dpo_w1"] = ((df.dpo_ans - df.rating).abs() <= 1).astype(int)
    g = (df.groupby(["person", "n"]).agg(
        base_exact=("base_exact", lambda s: 100 * s.mean()),
        dpo_exact=("dpo_exact", lambda s: 100 * s.mean()),
        base_w1=("base_w1", lambda s: 100 * s.mean()),
        dpo_w1=("dpo_w1", lambda s: 100 * s.mean()),
    ).reset_index())
    return g


def plot_person(runs, person, sig, outdir):
    sub = runs[runs.person == person]
    colors = plt.cm.tab10(np.linspace(0, 1, len(TRAITS)))

    # individual per-trait plots
    for trait in TRAITS:
        ns, mean, lo, hi = trajectory(runs, person, trait)
        user = sub[f"user_{trait}"].iloc[0]
        base = sub[f"base_er_{trait}"].iloc[0]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(ns, mean, color="C0", lw=2, label="DPO model E[r] score")
        ax.fill_between(ns, lo, hi, color="C0", alpha=0.25, label="95% CI (10 reps)")
        ax.axhline(user, ls="--", color="crimson", lw=2, label=f"person's IPIP-50 ({user:.2f})")
        ax.axhline(base, ls=":", color="gray", lw=1.5, label=f"base model ({base:.2f})")
        ax.scatter([ns[0]], [base], color="gray", zorder=5)
        ax.set_xlabel("n  (number of DPO preference questions)")
        ax.set_ylabel("IPIP-50 trait score (1–5)")
        ax.set_ylim(1, 5)
        ax.set_title(f"{person} — {TRAIT_LABEL[trait]}")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(outdir / f"traj_{person}_{trait}.png", dpi=110)
        plt.close(fig)

    # composite plot: all 5 traits, one color each, user line same color
    fig, ax = plt.subplots(figsize=(9, 6))
    for c, trait in zip(colors, TRAITS):
        ns, mean, lo, hi = trajectory(runs, person, trait)
        user = sub[f"user_{trait}"].iloc[0]
        ax.plot(ns, mean, color=c, lw=2, label=TRAIT_LABEL[trait])
        ax.fill_between(ns, lo, hi, color=c, alpha=0.15)
        ax.axhline(user, ls="--", color=c, lw=1.5)
    ax.set_xlabel("n  (number of DPO preference questions)")
    ax.set_ylabel("IPIP-50 trait score (1–5)")
    ax.set_ylim(1, 5)
    ax.set_title(f"{person} — all traits (solid=DPO trajectory, dashed=person's score)")
    ax.legend(fontsize=8, loc="best", title="trait (color)")
    fig.tight_layout()
    fig.savefig(outdir / f"traj_{person}_composite.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../experiment_artifacts/pa_ipip_full")
    args = ap.parse_args()
    d = Path(args.dir)

    runs, items = load_merged(d)
    people = sorted(runs.person.unique())
    print(f"merged: {len(runs)} valid jobs, {len(items)} item rows; people={people}")
    cov = runs.groupby("person").agg(n_min=("n", "min"), n_max=("n", "max"),
                                     cells=("n", "nunique"), jobs=("b", "size"))
    print(cov)

    runs.to_csv(d / "merged_runs.csv", index=False)
    items.to_csv(d / "merged_items.csv", index=False)

    sig = significance(runs, items, people)
    sig["verdict"] = sig.apply(verdict, axis=1)
    sig.to_csv(d / "convergence_significance.csv", index=False)
    print("\n=== convergence significance (per trait, per person) ===")
    with pd.option_context("display.width", 220, "display.max_columns", 50):
        print(sig.to_string(index=False))

    ac = answer_coincidence(items, people)
    ac.to_csv(d / "answer_coincidence.csv", index=False)
    print("\n=== answer coincidence (exact / within-1, % of 50 items) — base vs DPO ===")
    show = ac[ac.n.isin([1, 25, 50, 75, 100])]
    with pd.option_context("display.width", 220):
        print(show.round(1).to_string(index=False))

    for person in people:
        plot_person(runs, person, sig, d)
    print(f"\nwrote 12 plots + tables to {d}")

    # short summary
    print("\n=== SUMMARY: which traits converge / flat / diverge ===")
    for person in people:
        ps = sig[sig.person == person]
        for _, r in ps.iterrows():
            print(f"  {person:16s} {TRAIT_LABEL[r.trait]:34s} {r.verdict:9s} "
                  f"(base gap {r.base_gap:.2f} -> n100 gap {r.dpo_n100_gap:.2f}, "
                  f"slope {r.slope:+.4f} p={r.slope_p:.3f})")


if __name__ == "__main__":
    main()
