#!/usr/bin/env python3
"""For each person, find the BEST DPO model -- the (n,b) run whose IPIP-50 trait
scores (E[r] based) have the smallest average absolute gap to that person's own
IPIP-50 scores, averaged across the five traits. Then draw a grouped bar chart:
per trait, one bar for the person, one for the BASE model, one for the BEST DPO
model, and one for the OPPOSITE (anti-preference) DPO model trained at that same
best n on the person's flipped preferences (chosen<->rejected).

The opposite-DPO bars come from a SEPARATE results dir (--opp-dir) produced by
run_pa_opp.py; if that dir has no usable rows for a person we simply omit the
4th bar so the plot still renders against the original sweep alone.
"""
import argparse, csv, glob, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAITS = ["extraversion", "agreeableness", "conscientiousness",
          "emotional_stability", "intellect_imagination"]
LABEL = {
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "conscientiousness": "Conscientiousness",
    "emotional_stability": "Emotional\nStability",
    "intellect_imagination": "Openness\n(Intellect)",
}
OPP_COLOR = "#8e44ad"  # purple -- distinct from red/grey/blue


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_runs(directory):
    """Prefer merged_runs.csv; else concat any runs_shard*.csv in the dir."""
    merged = os.path.join(directory, "merged_runs.csv")
    if os.path.exists(merged):
        return load(merged)
    rows = []
    for p in sorted(glob.glob(os.path.join(directory, "runs_shard*.csv"))):
        rows.extend(load(p))
    return rows


def mean_ci(vals):
    """Return (mean, 95% t-interval half-width) for a 1-D array of reps."""
    vals = np.asarray(vals, dtype=float)
    m = float(vals.mean())
    if len(vals) > 1 and vals.std(ddof=1) > 0:
        half = float(stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1))
    else:
        half = 0.0
    return m, half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../experiment_artifacts/pa_ipip_full")
    ap.add_argument("--opp-dir", default="../experiment_artifacts/pa_ipip_opp",
                    help="dir with opposite-preference (anti-pref) DPO results")
    args = ap.parse_args()

    rows = [r for r in load(os.path.join(args.dir, "merged_runs.csv"))
            if r.get("valid") == "1"]
    people = sorted({r["person"] for r in rows})

    # opposite-preference results (may be absent)
    opp_rows = []
    if os.path.isdir(args.opp_dir):
        opp_rows = [r for r in load_runs(args.opp_dir) if r.get("valid") == "1"]

    for person in people:
        prows = [r for r in rows if r["person"] == person]
        # user scores are constant across rows; read from the first
        user = {t: float(prows[0][f"user_{t}"]) for t in TRAITS}
        base = {t: float(prows[0][f"base_er_{t}"]) for t in TRAITS}  # constant

        # group rows by n, collect the per-rep dpo trait scores
        by_n = {}
        for r in prows:
            by_n.setdefault(int(r["n"]), []).append(r)

        # best n = lowest mean (over its reps) average |dpo_er - user| gap
        def row_gap(r):
            return np.mean([abs(float(r[f"dpo_er_{t}"]) - user[t]) for t in TRAITS])

        def n_mean_gap(n):
            return np.mean([row_gap(r) for r in by_n[n]])

        best_n = min(by_n, key=n_mean_gap)
        reps = by_n[best_n]
        nrep = len(reps)

        # per-trait mean and 95% CI (t-interval) across the reps at best_n
        model, ci = {}, {}
        for t in TRAITS:
            model[t], ci[t] = mean_ci([float(r[f"dpo_er_{t}"]) for r in reps])
        g = n_mean_gap(best_n)
        base_g = np.mean([abs(base[t] - user[t]) for t in TRAITS])

        # opposite-preference model at the SAME best n (separate results dir)
        opp_reps = [r for r in opp_rows
                    if r["person"] == person and int(r["n"]) == best_n]
        opp, opp_ci, opp_g, opp_nrep = None, None, None, 0
        if opp_reps:
            opp, opp_ci = {}, {}
            for t in TRAITS:
                opp[t], opp_ci[t] = mean_ci([float(r[f"dpo_er_{t}"]) for r in opp_reps])
            opp_nrep = len(opp_reps)
            opp_g = float(np.mean([abs(opp[t] - user[t]) for t in TRAITS]))

        # ---- grouped bar chart ----
        x = np.arange(len(TRAITS))
        n_bars = 4 if opp else 3
        w = 0.8 / n_bars
        fig, ax = plt.subplots(figsize=(12, 6))
        if opp:
            offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
        else:
            offsets = [-w, 0.0, w]

        bu = ax.bar(x + offsets[0], [user[t] for t in TRAITS], w,
                    label=f"{person} (actual)", color="#c0392b")
        bb = ax.bar(x + offsets[1], [base[t] for t in TRAITS], w,
                    label="Base model (no DPO)", color="#7f8c8d")
        bm = ax.bar(x + offsets[2], [model[t] for t in TRAITS], w,
                    yerr=[ci[t] for t in TRAITS], capsize=4,
                    error_kw=dict(ecolor="#1b3b53", lw=1.2),
                    label=f"Best DPO model (n={best_n}, {nrep} reps; 95% CI)",
                    color="#2980b9")
        ax.bar_label(bu, fmt="%.2f", padding=2, fontsize=8)
        ax.bar_label(bb, fmt="%.2f", padding=2, fontsize=8)
        ax.bar_label(bm, fmt="%.2f", padding=2, fontsize=8)
        if opp:
            bo = ax.bar(x + offsets[3], [opp[t] for t in TRAITS], w,
                        yerr=[opp_ci[t] for t in TRAITS], capsize=4,
                        error_kw=dict(ecolor="#4a235a", lw=1.2),
                        label=f"Opposite-pref DPO (n={best_n}, {opp_nrep} reps; 95% CI)",
                        color=OPP_COLOR)
            ax.bar_label(bo, fmt="%.2f", padding=2, fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[t] for t in TRAITS])
        ax.set_ylabel("IPIP-50 trait score (1-5)")
        ax.set_ylim(1, 5)
        title = (f"{person}: best DPO model vs. actual personality\n"
                 f"avg |gap| = {g:.3f}  (base model avg |gap| = {base_g:.3f}")
        if opp:
            title += f"; opposite-pref avg |gap| = {opp_g:.3f}"
        title += ")"
        ax.set_title(title, fontsize=11)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        out = os.path.join(args.dir, f"bestbar_{person}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)

        print(f"{person}: best n={best_n} ({nrep} reps)  "
              f"avg|gap|={g:.3f} (base {base_g:.3f}"
              + (f", opposite {opp_g:.3f}, {opp_nrep} reps" if opp else ", opposite N/A")
              + ")")
        for t in TRAITS:
            line = (f"    {t:24s} user={user[t]:.2f}  "
                    f"model={model[t]:.2f}±{ci[t]:.2f}  base={base[t]:.2f}")
            if opp:
                line += f"  opp={opp[t]:.2f}±{opp_ci[t]:.2f}"
            line += f"  |Δ|={abs(model[t]-user[t]):.2f}"
            print(line)
        print(f"    -> {out}")


if __name__ == "__main__":
    main()
