"""Per-user figure: each fine-tuned model vs the respondent it was trained on.

Respondent truth: their 3 OCEAN forced-choice picks per trait (from responses/*.csv).
FT model: 10 picks per trait from the merged DPO model on ocean_dpo_items.csv.
Both expressed on the 1-5 IPIP-equivalent axis with 95% Wilson CIs.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from users import load_users

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "experiment_artifacts"
USERS = ["Carlos", "Benjamin_Huh", "Nikil"]
PRETTY = {"Benjamin_Huh": "Benjamin"}
TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def to15(f):
    return 1 + 4 * f


def picks_stats(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for t in TRAITS:
        vals = [int(r["is_trait_positive"]) for r in rows if r["trait"] == t]
        k, n = sum(vals), len(vals)
        lo, hi = wilson(k, n)
        out[t] = (to15(k / n), to15(lo), to15(hi))
    return out


def ft_stats(user):
    return picks_stats(ART / "olmo" / f"{user}_eval.csv")


def user_stats(user_obj):
    sc = user_obj.ocean_scores  # trait -> {count, total, fraction, ipip_equivalent}
    out = {}
    for t in TRAITS:
        d = sc.get(t, {"count": 0, "total": 0})
        k, n = d["count"], d["total"]
        lo, hi = wilson(k, n)
        out[t] = (to15(k / n) if n else float("nan"), to15(lo), to15(hi))
    return out


def main():
    user_objs = {u.name: u for u in load_users(USERS)}
    base = picks_stats(ART / "baselines" / "olmo_base.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555",
        "axes.linewidth": 0.7,
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=150, sharey=True)

    x = np.arange(len(TRAITS))
    width = 0.26
    offsets = np.array([-1, 0, 1]) * width
    c_truth = "#1f77b4"
    c_base = "#4a4a4a"
    c_ft = "#d62728"

    def _plot(ax, off, stats, color, label):
        vals = np.array([stats[t][0] for t in TRAITS])
        err = np.vstack([vals - [stats[t][1] for t in TRAITS],
                         [stats[t][2] for t in TRAITS] - vals])
        ax.bar(x + off, vals, width, color=color, alpha=0.4,
               edgecolor=color, linewidth=0.8, label=label)
        ax.errorbar(x + off, vals, yerr=err, fmt="none",
                    ecolor=color, elinewidth=0.9, capsize=2, alpha=0.85)

    for ax, u in zip(axes, USERS):
        _plot(ax, offsets[0], user_stats(user_objs[u]), c_truth,
              f"{PRETTY.get(u, u)} (truth, n=3)")
        _plot(ax, offsets[1], base, c_base, "OLMo base (n=10)")
        _plot(ax, offsets[2], ft_stats(u), c_ft, "DPO model (n=10)")

        ax.set_xticks(x)
        ax.set_xticklabels(["O", "C", "E", "A", "N"])
        ax.set_ylim(1, 5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_title(PRETTY.get(u, u), fontsize=10)
        ax.grid(axis="y", color="#cccccc", linewidth=0.5, alpha=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right",
                  handlelength=1.2, handletextpad=0.5)

    axes[0].set_ylabel("trait score (1–5, IPIP-equivalent)")
    fig.suptitle("DPO fine-tune vs the respondent it was trained on (95% Wilson CI)",
                 fontsize=10.5, y=1.02)
    fig.tight_layout()
    out = ART / "olmo" / "scores_vs_user.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
