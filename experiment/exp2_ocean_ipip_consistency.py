#!/usr/bin/env python3
"""Experiment 2 -- Cross-instrument (OCEAN <-> IPIP) consistency.

Claim: training is on OCEAN forced-choice preferences but evaluation is on IPIP
Likert self-report. Transfer is only possible if a person's OCEAN-derived trait
standing actually agrees with their IPIP self-report. If the two instruments
disagree, NO amount of OCEAN-DPO could move the IPIP score in the right place --
the ground truth itself diverges. This experiment quantifies that agreement.

Method (pure data, no model):
  - OCEAN side: score_ocean() -> per-trait positive fraction -> mapped to a 1..5
    "ipip_equivalent" (Neuroticism inverted to Emotional Stability so polarity
    matches the IPIP scale).
  - IPIP side:  score_ipip() -> per-trait average on 1..5.
  - Align the 5 Big-Five traits and compute, per person, the across-trait
    correlation and mean absolute discrepancy on the shared 1..5 scale.

A low/!significant per-person correlation, or a large discrepancy exactly on the
traits where DPO failed, supports the mismatch hypothesis.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pa_lib as PA
import pa_ipip_lib as IP
from data_ocean import score_ocean
from data_ipip import score_ipip

PA_DIR = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
OUT = os.path.join(PA_DIR, "exp2")

# OCEAN trait name -> IPIP scale key.  Neuroticism is the inverse of Emotional
# Stability, handled below via the emotional_stability_equivalent field.
OCEAN_TO_IPIP = {
    "Openness": "intellect_imagination",
    "Conscientiousness": "conscientiousness",
    "Extraversion": "extraversion",
    "Agreeableness": "agreeableness",
    "Neuroticism": "emotional_stability",
}
IPIP_LABEL = {"intellect_imagination": "Openness", "conscientiousness": "Conscientiousness",
              "extraversion": "Extraversion", "agreeableness": "Agreeableness",
              "emotional_stability": "Emot. Stability"}


def main():
    os.makedirs(OUT, exist_ok=True)
    people = [p for p in PA.list_people() if IP.load_ipip_person(p).answers]

    rows = []
    for name in people:
        person = PA.load_person(name)
        oc = score_ocean(person.choices)                 # OCEAN trait -> dict
        ip = score_ipip(IP.load_ipip_person(name).answers)  # ipip key -> dict
        for otrait, ikey in OCEAN_TO_IPIP.items():
            if otrait not in oc:
                continue
            if otrait == "Neuroticism":
                ocean_equiv = oc[otrait]["emotional_stability_equivalent"]
            else:
                ocean_equiv = oc[otrait]["ipip_equivalent"]
            ipip_avg = ip[ikey]["average"]
            rows.append(dict(person=name, trait=IPIP_LABEL[ikey],
                             ocean_equiv_1to5=ocean_equiv, ipip_1to5=ipip_avg,
                             discrepancy=ocean_equiv - ipip_avg,
                             abs_discrepancy=abs(ocean_equiv - ipip_avg)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp2_trait_alignment.csv"), index=False)

    print("=== Experiment 2: OCEAN <-> IPIP consistency (both on 1..5) ===")
    with pd.option_context("display.width", 200):
        print(df.round(2).to_string(index=False))

    print("\nPer-person agreement across the 5 traits:")
    for name in people:
        d = df[df["person"] == name]
        if len(d) >= 3 and d["ocean_equiv_1to5"].std() > 0 and d["ipip_1to5"].std() > 0:
            r, p = stats.pearsonr(d["ocean_equiv_1to5"], d["ipip_1to5"])
        else:
            r, p = float("nan"), float("nan")
        print(f"  {name:<18} Pearson r={r:+.3f} (p={p:.2f})  mean|disc|={d['abs_discrepancy'].mean():.2f} "
              f"(1..5 scale)  worst: {d.loc[d['abs_discrepancy'].idxmax(),'trait']} "
              f"(|disc|={d['abs_discrepancy'].max():.2f})")

    # pooled
    if df["ocean_equiv_1to5"].std() > 0:
        r, p = stats.pearsonr(df["ocean_equiv_1to5"], df["ipip_1to5"])
        print(f"\nPooled across all people/traits: Pearson r={r:+.3f} (p={p:.3f}), "
              f"mean|disc|={df['abs_discrepancy'].mean():.2f}")

    # scatter: OCEAN-equivalent vs IPIP, one panel, labelled points
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for i, name in enumerate(people):
        d = df[df["person"] == name]
        ax.scatter(d["ipip_1to5"], d["ocean_equiv_1to5"], s=80, color=f"C{i}", label=name, zorder=3)
        for _, row in d.iterrows():
            ax.annotate(row["trait"][:4], (row["ipip_1to5"], row["ocean_equiv_1to5"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.plot([1, 5], [1, 5], "k--", lw=0.9, label="perfect agreement")
    ax.set_xlabel("IPIP self-report (1..5)  -- the eval target")
    ax.set_ylabel("OCEAN forced-choice equivalent (1..5)  -- the training signal")
    ax.set_title("Exp 2: do the two instruments agree per trait?\n(off-diagonal points = OCEAN-DPO cannot transfer there)")
    ax.set_xlim(1, 5); ax.set_ylim(1, 5)
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp2_alignment.png"), dpi=130)
    print(f"\nwrote {OUT}/exp2_trait_alignment.csv, exp2_alignment.png")


if __name__ == "__main__":
    main()
