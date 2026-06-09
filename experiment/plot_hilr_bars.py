#!/usr/bin/env python3
"""Standalone higher-learning-rate comparison bars (separate from every other plot).

At each person's best n (read from the original 5e-5 sweep's merged_runs.csv), we
re-ran DPO at higher learning rates -- both on the person's real preferences
(normal) and on the flipped preferences (opposite/anti-pref). For each learning
rate this draws, per Big-Five trait, four bars:

    actual (red)  |  base model (grey)  |  new DPO (blue)  |  new opposite DPO (purple)

with 95% t-interval error bars on the two DPO bars (10 reps each). One PNG per
person per learning rate. Nothing here touches plot_best_model_bars.py,
_make_bestbar_html.py, or any existing artifact.

Layout of the high-LR results dir (--hilr-dir):
    <hilr-dir>/<tag>_normal/merged_runs.csv   (or runs_shard*.csv)
    <hilr-dir>/<tag>_opp/merged_runs.csv
for each (display-LR, tag) in --lrs, e.g. "1e-4:lr1e4,2e-4:lr2e4".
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
C_USER, C_BASE, C_DPO, C_OPP = "#c0392b", "#7f8c8d", "#2980b9", "#8e44ad"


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
    """(mean, 95% t-interval half-width) for a 1-D list of reps."""
    vals = np.asarray(vals, dtype=float)
    m = float(vals.mean())
    if len(vals) > 1 and vals.std(ddof=1) > 0:
        half = float(stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1))
    else:
        half = 0.0
    return m, half


def best_n_for(prows, user):
    """Best n = lowest mean-over-reps avg|dpo_er - user| gap (same as bestbar)."""
    by_n = {}
    for r in prows:
        by_n.setdefault(int(r["n"]), []).append(r)

    def n_mean_gap(n):
        return np.mean([np.mean([abs(float(r[f"dpo_er_{t}"]) - user[t]) for t in TRAITS])
                        for r in by_n[n]])

    return int(min(by_n, key=n_mean_gap))


def trait_mean_ci(reps):
    """Per-trait (mean, ci) dicts from a list of run rows."""
    m, c = {}, {}
    for t in TRAITS:
        m[t], c[t] = mean_ci([float(r[f"dpo_er_{t}"]) for r in reps])
    return m, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-dir", default="../experiment_artifacts/pa_ipip_full",
                    help="original 5e-5 sweep (best n + user + base)")
    ap.add_argument("--hilr-dir", default="../experiment_artifacts/pa_ipip_hilr")
    ap.add_argument("--lrs", default="1e-4:lr1e4,2e-4:lr2e4",
                    help="comma list of display-LR:dir-tag pairs")
    args = ap.parse_args()

    full = [r for r in load(os.path.join(args.full_dir, "merged_runs.csv"))
            if r.get("valid") == "1"]
    people = sorted({r["person"] for r in full})
    lrs = [tuple(x.split(":")) for x in args.lrs.split(",")]

    for disp, tag in lrs:
        norm_dir = os.path.join(args.hilr_dir, f"{tag}_normal")
        opp_dir = os.path.join(args.hilr_dir, f"{tag}_opp")
        norm_rows = [r for r in load_runs(norm_dir) if r.get("valid") == "1"]
        opp_rows = [r for r in load_runs(opp_dir) if r.get("valid") == "1"]

        for person in people:
            prows = [r for r in full if r["person"] == person]
            user = {t: float(prows[0][f"user_{t}"]) for t in TRAITS}
            base = {t: float(prows[0][f"base_er_{t}"]) for t in TRAITS}
            best_n = best_n_for(prows, user)

            nreps = [r for r in norm_rows
                     if r["person"] == person and int(r["n"]) == best_n]
            oreps = [r for r in opp_rows
                     if r["person"] == person and int(r["n"]) == best_n]
            if not nreps or not oreps:
                print(f"[skip] {person} @ lr={disp}: "
                      f"normal={len(nreps)} reps, opposite={len(oreps)} reps")
                continue
            dpo, dpo_ci = trait_mean_ci(nreps)
            opp, opp_ci = trait_mean_ci(oreps)

            g = lambda d: float(np.mean([abs(d[t] - user[t]) for t in TRAITS]))
            base_g, dpo_g, opp_g = g(base), g(dpo), g(opp)

            # ---- 4 grouped bars ----
            x = np.arange(len(TRAITS))
            w = 0.8 / 4
            off = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
            fig, ax = plt.subplots(figsize=(12, 6))
            bu = ax.bar(x + off[0], [user[t] for t in TRAITS], w,
                        label=f"{person} (actual)", color=C_USER)
            bb = ax.bar(x + off[1], [base[t] for t in TRAITS], w,
                        label="Base model (no DPO)", color=C_BASE)
            bm = ax.bar(x + off[2], [dpo[t] for t in TRAITS], w,
                        yerr=[dpo_ci[t] for t in TRAITS], capsize=4,
                        error_kw=dict(ecolor="#1b3b53", lw=1.2),
                        label=f"DPO @ lr={disp} (n={best_n}, {len(nreps)} reps; 95% CI)",
                        color=C_DPO)
            bo = ax.bar(x + off[3], [opp[t] for t in TRAITS], w,
                        yerr=[opp_ci[t] for t in TRAITS], capsize=4,
                        error_kw=dict(ecolor="#4a235a", lw=1.2),
                        label=f"Opposite-pref DPO @ lr={disp} (n={best_n}, {len(oreps)} reps; 95% CI)",
                        color=C_OPP)
            for bars in (bu, bb, bm, bo):
                ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

            ax.set_xticks(x)
            ax.set_xticklabels([LABEL[t] for t in TRAITS])
            ax.set_ylabel("IPIP-50 trait score (1-5)")
            ax.set_ylim(1, 5)
            ax.set_title(
                f"{person}: higher learning rate (lr={disp}) at best n={best_n}\n"
                f"avg |gap|  DPO={dpo_g:.3f}  base={base_g:.3f}  opposite={opp_g:.3f}",
                fontsize=11)
            ax.legend(loc="upper right", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            os.makedirs(args.hilr_dir, exist_ok=True)
            out = os.path.join(args.hilr_dir, f"hilr_bars_{tag}_{person}.png")
            fig.savefig(out, dpi=130)
            plt.close(fig)

            print(f"{person} lr={disp}: best n={best_n}  "
                  f"avg|gap| DPO={dpo_g:.3f} base={base_g:.3f} opp={opp_g:.3f}")
            for t in TRAITS:
                print(f"    {t:24s} user={user[t]:.2f}  base={base[t]:.2f}  "
                      f"DPO={dpo[t]:.2f}±{dpo_ci[t]:.2f}  opp={opp[t]:.2f}±{opp_ci[t]:.2f}")
            print(f"    -> {out}")


if __name__ == "__main__":
    main()
