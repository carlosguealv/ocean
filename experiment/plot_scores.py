"""Small, professional figure of per-trait OCEAN scores with 95% Wilson CIs."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "experiment_artifacts"
BASE = ART / "baselines" / "olmo_base.csv"
USERS = ["Carlos", "Benjamin_Huh", "Nikil"]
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


def load(path):
    return {r["item_id"]: r for r in csv.DictReader(open(path))}


def trait_stats(picks):
    out = {}
    for t in TRAITS:
        vals = [int(r["is_trait_positive"]) for r in picks.values() if r["trait"] == t]
        k, n = sum(vals), len(vals)
        lo, hi = wilson(k, n)
        out[t] = (to15(k / n), to15(lo), to15(hi))
    return out


def main():
    series = {"OLMo-7B-SFT (base)": trait_stats(load(BASE))}
    pretty = {"Benjamin_Huh": "Benjamin"}
    for u in USERS:
        label = f"{pretty.get(u, u)} DPO"
        series[label] = trait_stats(load(ART / "olmo" / f"{u}_eval.csv"))

    x = np.arange(len(TRAITS))
    width = 0.2
    offsets = np.linspace(-1.5, 1.5, len(series)) * width

    colors = ["#4a4a4a", "#1f77b4", "#2ca02c", "#d62728"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555",
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    })
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    for (label, stats), off, col in zip(series.items(), offsets, colors):
        vals = np.array([stats[t][0] for t in TRAITS])
        los = np.array([stats[t][1] for t in TRAITS])
        his = np.array([stats[t][2] for t in TRAITS])
        yerr = np.vstack([vals - los, his - vals])
        ax.bar(x + off, vals, width, label=label, color=col, alpha=0.45,
               edgecolor=col, linewidth=0.8)
        ax.errorbar(x + off, vals, yerr=yerr, fmt="none",
                    ecolor=col, elinewidth=0.9, capsize=2, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([t[:5] if len(t) > 5 else t for t in TRAITS])
    ax.set_xticklabels(["Openness", "Conscient.", "Extravers.", "Agreeabl.", "Neurotic."])
    ax.set_ylim(1, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("trait score (1–5, IPIP-equivalent)")
    ax.set_title("OCEAN test: base OLMo vs DPO fine-tunes (95% Wilson CI)",
                 fontsize=10, pad=8)
    ax.grid(axis="y", color="#cccccc", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2,
              handlelength=1.4, columnspacing=1.0)
    fig.tight_layout()
    out = ART / "olmo" / "scores_figure.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
