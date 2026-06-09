"""Plot IPIP-50 OCEAN scores: each respondent + base OLMo + their DPO model.

IPIP-50 scoring gives each trait a 1-5 average from 10 items (with reverse-coded
keying). We display the five OCEAN traits on a common axis. Note that IPIP
measures *Emotional Stability* (= 6 - Neuroticism), so for the N bar we plot
6 - emotional_stability so higher = more neurotic, matching the OCEAN convention
used in our earlier forced-choice plots.

Per-trait 95% CI: trait average is a mean of 10 items each on 1-5; we report
mean +/- 1.96 * sem(items).
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_ipip import IPIP_SCALES, score_ipip
from users import load_users

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "experiment_artifacts"
USERS = ["Carlos", "Benjamin_Huh", "Nikil"]
PRETTY = {"Benjamin_Huh": "Benjamin"}

# Five OCEAN traits in the order we want them shown.
OCEAN_LABELS = ["O", "C", "E", "A", "N"]
# Mapping each OCEAN label to (IPIP scale key, polarity sign).
#  +1 = use IPIP scale value as-is.
#  -1 = use 6 - IPIP scale value (used to flip Emotional Stability -> Neuroticism).
SCALE_MAP = [
    ("intellect_imagination", +1),
    ("conscientiousness",     +1),
    ("extraversion",          +1),
    ("agreeableness",         +1),
    ("emotional_stability",   -1),
]
SCALE_BY_KEY = {s.key: s for s in IPIP_SCALES}


def load_ipip_csv(path: Path) -> dict[int, int]:
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            v = r.get("value")
            if v:
                out[int(r["item_id"])] = int(v)
    return out


def trait_mean_ci(answers: dict[int, int], scale_key: str, polarity: int):
    """Return (mean_1_5, lo, hi) for one OCEAN trait given raw 1-5 IPIP answers."""
    scale = SCALE_BY_KEY[scale_key]
    vals = []
    for i in scale.positive:
        a = answers.get(i)
        if a is not None:
            vals.append(a)
    for i in scale.negative:
        a = answers.get(i)
        if a is not None:
            vals.append(6 - a)
    if polarity == -1:
        vals = [6 - v for v in vals]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    m = float(np.mean(vals))
    if len(vals) > 1:
        sem = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
        half = 1.96 * sem
    else:
        half = 0.0
    return m, max(1.0, m - half), min(5.0, m + half)


def stats(answers):
    return {lab: trait_mean_ci(answers, key, pol)
            for lab, (key, pol) in zip(OCEAN_LABELS, SCALE_MAP)}


def main():
    user_objs = {u.name: u for u in load_users(USERS)}
    base = stats(load_ipip_csv(ART / "baselines" / "olmo_base_ipip.csv"))
    fts = {u: stats(load_ipip_csv(ART / "olmo" / f"{u}_ipip.csv")) for u in USERS}
    truth = {u: stats(user_objs[u].ipip_answers) for u in USERS}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555",
        "axes.linewidth": 0.7,
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=150, sharey=True)

    x = np.arange(len(OCEAN_LABELS))
    width = 0.26
    offsets = np.array([-1, 0, 1]) * width
    c_truth = "#1f77b4"
    c_base = "#4a4a4a"
    c_ft = "#d62728"

    def _bar(ax, off, stats_dict, color, label):
        v = np.array([stats_dict[t][0] for t in OCEAN_LABELS])
        lo = np.array([stats_dict[t][1] for t in OCEAN_LABELS])
        hi = np.array([stats_dict[t][2] for t in OCEAN_LABELS])
        err = np.vstack([v - lo, hi - v])
        ax.bar(x + off, v, width, color=color, alpha=0.4,
               edgecolor=color, linewidth=0.8, label=label)
        ax.errorbar(x + off, v, yerr=err, fmt="none",
                    ecolor=color, elinewidth=0.9, capsize=2, alpha=0.85)

    for ax, u in zip(axes, USERS):
        _bar(ax, offsets[0], truth[u], c_truth, f"{PRETTY.get(u, u)} (IPIP, n=10/trait)")
        _bar(ax, offsets[1], base, c_base, "OLMo base (IPIP)")
        _bar(ax, offsets[2], fts[u], c_ft, "DPO model (IPIP)")

        ax.set_xticks(x)
        ax.set_xticklabels(OCEAN_LABELS)
        ax.set_ylim(1, 5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_title(PRETTY.get(u, u), fontsize=10)
        ax.grid(axis="y", color="#cccccc", linewidth=0.5, alpha=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right",
                  handlelength=1.2, handletextpad=0.5)

    axes[0].set_ylabel("IPIP-50 trait avg (1–5)")
    fig.suptitle("IPIP-50 OCEAN: respondent vs base OLMo vs their DPO model (95% CI)",
                 fontsize=10.5, y=1.02)
    fig.tight_layout()
    out = ART / "olmo" / "ipip_vs_user.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
