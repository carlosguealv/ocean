"""Aggregate the 3 per-user OCEAN comparisons into a single report.

Per-user table: Δ per trait (FT - base) and Holm-adjusted McNemar p-values.
Pooled analysis: stack the (10 items x 3 user FTs) = 30 paired observations
per trait, then exact McNemar + Holm across the 5 traits — this is the
higher-powered test, since each user contributes 10 items.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "experiment_artifacts"
BASE_CSV = ART / "baselines" / "olmo_base.csv"
USERS = ["Carlos", "Benjamin_Huh", "Nikil"]
TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]


def load(path):
    return {r["item_id"]: r for r in csv.DictReader(open(path))}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, p=0.5, alternative="two-sided").pvalue)


def holm(ps):
    m = len(ps)
    idx = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for rk, i in enumerate(idx):
        run = max(run, min(1.0, (m - rk) * ps[i]))
        adj[i] = run
    return adj


def to_15(f):
    return 1 + 4 * f


def main():
    base = load(BASE_CSV)
    fts = {u: load(ART / "olmo" / f"{u}_eval.csv") for u in USERS}

    # per-trait pooled
    pooled = {t: {"b": 0, "c": 0, "n": 0, "base_pos": 0, "ft_pos": 0} for t in TRAITS}
    for u in USERS:
        for iid, row in base.items():
            t = row["trait"]
            bp = int(row["is_trait_positive"])
            fp = int(fts[u][iid]["is_trait_positive"])
            pooled[t]["n"] += 1
            pooled[t]["base_pos"] += bp
            pooled[t]["ft_pos"] += fp
            if bp == 1 and fp == 0:
                pooled[t]["b"] += 1
            elif bp == 0 and fp == 1:
                pooled[t]["c"] += 1

    pvals = [mcnemar(pooled[t]["b"], pooled[t]["c"]) for t in TRAITS]
    p_holm = holm(pvals)

    lines = []
    lines.append("# OCEAN test: allenai/OLMo-7B-SFT vs DPO fine-tunes\n")
    lines.append(
        "DPO trained on each respondent's 15 OCEAN preference pairs "
        "(LoRA r=16, beta=0.1, 5 epochs, lr=5e-5). "
        "OCEAN test scored on all 50 items in `ocean_dpo_items.csv` "
        "by comparing log-prob(option_A | scenario) vs log-prob(option_B | scenario). "
        "Trait score = fraction of the 10 items per trait where the model picks the trait-positive option, "
        "rescaled to the 1-5 IPIP-equivalent axis as 1+4f.\n"
    )

    # per-user table
    lines.append("## Per-user trait scores (1-5 scale, 95% Wilson CI on the fraction)\n")
    lines.append("| Trait | base OLMo | Carlos DPO | Benjamin DPO | Nikil DPO |")
    lines.append("|---|---|---|---|---|")
    for t in TRAITS:
        cells = []
        for src in [None, "Carlos", "Benjamin_Huh", "Nikil"]:
            d = base if src is None else fts[src]
            vals = [int(r["is_trait_positive"]) for r in d.values() if r["trait"] == t]
            k = sum(vals); n = len(vals)
            lo, hi = wilson_ci(k, n)
            cells.append(f"{to_15(k/n):.2f} (CI [{to_15(lo):.2f},{to_15(hi):.2f}])")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("")

    # per-user paired tests
    lines.append("## Paired McNemar (per user, Holm-adjusted within that user's 5 traits)\n")
    lines.append("| User | Trait | Δ (FT-base, 1-5) | discord b/c | p (raw) | p (Holm) |")
    lines.append("|---|---|---|---|---|---|")
    for u in USERS:
        rows_raw = []
        for t in TRAITS:
            b = c = 0; bk = 0; fk = 0; n = 0
            for iid, brow in base.items():
                if brow["trait"] != t:
                    continue
                bp = int(brow["is_trait_positive"])
                fp = int(fts[u][iid]["is_trait_positive"])
                n += 1; bk += bp; fk += fp
                if bp == 1 and fp == 0: b += 1
                elif bp == 0 and fp == 1: c += 1
            rows_raw.append({"t": t, "b": b, "c": c, "bk": bk, "fk": fk, "n": n,
                             "delta": to_15(fk/n) - to_15(bk/n),
                             "p": mcnemar(b, c)})
        u_holm = holm([r["p"] for r in rows_raw])
        for r, ph in zip(rows_raw, u_holm):
            lines.append(f"| {u} | {r['t']} | {r['delta']:+.2f} | {r['b']}/{r['c']} | {r['p']:.3f} | {ph:.3f} |")
    lines.append("")

    # pooled
    lines.append("## Pooled across all 3 users (30 paired item-pairs per trait)\n")
    lines.append("Highest-powered test: stack each user's 10 items into one paired sample of n=30 per trait, then exact McNemar with Holm across the 5 traits.\n")
    lines.append("| Trait | n | base 1-5 (CI) | DPO 1-5 (CI) | Δ | discord b/c | p (raw) | p (Holm) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for t, p, ph in zip(TRAITS, pvals, p_holm):
        d = pooled[t]
        bl, bh = wilson_ci(d["base_pos"], d["n"])
        fl, fh = wilson_ci(d["ft_pos"], d["n"])
        lines.append(
            f"| {t} | {d['n']} | "
            f"{to_15(d['base_pos']/d['n']):.2f} (CI [{to_15(bl):.2f},{to_15(bh):.2f}]) | "
            f"{to_15(d['ft_pos']/d['n']):.2f} (CI [{to_15(fl):.2f},{to_15(fh):.2f}]) | "
            f"{to_15(d['ft_pos']/d['n']) - to_15(d['base_pos']/d['n']):+.2f} | "
            f"{d['b']}/{d['c']} | {p:.4f} | {ph:.4f} |"
        )
    lines.append("")

    lines.append("## Notes\n")
    lines.append("- Δ direction: negative = model picked fewer trait-positive options after DPO (e.g., less openness, less neuroticism).")
    lines.append("- The DPO training set is only 15 of the 50 OCEAN items; the other 35 are held-out generalization items.")
    lines.append("- McNemar uses only discordant pairs (b = base-positive but FT-negative, c = base-negative but FT-positive). With at most 30 such pairs per trait, even large effects need ~7+ discordant pairs in one direction to reach raw p<0.05.")
    out = ART / "olmo" / "REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
