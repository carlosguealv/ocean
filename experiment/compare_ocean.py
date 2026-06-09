"""Compare OCEAN scores between base OLMo and a DPO-fine-tuned variant.

For each trait, items are binary (model picked trait-positive option or not).
Across 10 items per trait, we report:
  - per-trait positive fractions (base, FT) on the 1-5 IPIP-equivalent scale
  - Wilson 95% confidence interval on the positive fraction
  - paired McNemar exact test on the 10 items
  - Holm-adjusted p-values across the 5 traits

Inputs are the per-item CSVs produced by eval_ocean_olmo.py.

Usage:
  python compare_ocean.py --base ARTIFACTS/baselines/olmo_base.csv \
                          --ft   ARTIFACTS/olmo/Carlos_eval.csv \
                          --out  ARTIFACTS/olmo/Carlos_compare.md
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List

from scipy.stats import binomtest

TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]


def load_picks(path: Path) -> Dict[str, Dict]:
    out = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["item_id"]] = {
                "trait": r["trait"],
                "is_trait_positive": int(r["is_trait_positive"]),
                "picked": r["picked"],
                "positive_option": r["positive_option"],
            }
    return out


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar from discordant counts (b = base+ FT-, c = base- FT+)."""
    n = b + c
    if n == 0:
        return 1.0
    res = binomtest(min(b, c), n, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(idx):
        candidate = (m - rank) * pvals[i]
        running_max = max(running_max, min(1.0, candidate))
        adj[i] = running_max
    return adj


def to_1_5(frac: float) -> float:
    return 1 + 4 * frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--ft", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", default="DPO")
    args = ap.parse_args()

    base = load_picks(args.base)
    ft = load_picks(args.ft)

    rows = []
    pvals_raw = []
    for trait in TRAITS:
        ids = sorted([k for k, v in base.items() if v["trait"] == trait])
        bvals = [base[i]["is_trait_positive"] for i in ids]
        fvals = [ft[i]["is_trait_positive"] for i in ids]
        n = len(ids)
        kb = sum(bvals)
        kf = sum(fvals)
        # discordant pairs
        b_only = sum(1 for x, y in zip(bvals, fvals) if x == 1 and y == 0)
        f_only = sum(1 for x, y in zip(bvals, fvals) if x == 0 and y == 1)
        p = mcnemar_exact(b_only, f_only)
        ci_b = wilson_ci(kb, n)
        ci_f = wilson_ci(kf, n)
        rows.append({
            "trait": trait, "n": n,
            "base_k": kb, "ft_k": kf,
            "base_frac": kb / n, "ft_frac": kf / n,
            "base_ipip": to_1_5(kb / n), "ft_ipip": to_1_5(kf / n),
            "base_ci": ci_b, "ft_ci": ci_f,
            "disc_b": b_only, "disc_f": f_only,
            "delta_frac": (kf - kb) / n,
            "p_raw": p,
        })
        pvals_raw.append(p)

    p_holm = holm(pvals_raw)
    for r, ph in zip(rows, p_holm):
        r["p_holm"] = ph

    lines = []
    lines.append(f"# OCEAN comparison: base OLMo vs {args.label}\n")
    lines.append(f"- base picks: `{args.base}`\n- DPO picks: `{args.ft}`\n")
    lines.append("Per-trait scores reported on (1) raw positive-fraction over 10 items and (2) the IPIP-equivalent 1-5 scale.")
    lines.append("CIs are 95% Wilson on the fraction; p-values are paired exact McNemar across the 10 items, Holm-adjusted across the 5 traits.\n")
    lines.append("| Trait | n | base k/n (1-5) | FT k/n (1-5) | Δ (FT-base) | base 95% CI | FT 95% CI | discordant b/f | p (raw) | p (Holm) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        bcb, bct = r["base_ci"]
        fcb, fct = r["ft_ci"]
        lines.append(
            f"| {r['trait']} | {r['n']} | {r['base_k']}/{r['n']} ({r['base_ipip']:.2f}) | "
            f"{r['ft_k']}/{r['n']} ({r['ft_ipip']:.2f}) | {r['delta_frac']:+.2f} | "
            f"[{bcb:.2f},{bct:.2f}] | [{fcb:.2f},{fct:.2f}] | {r['disc_b']}/{r['disc_f']} | "
            f"{r['p_raw']:.3f} | {r['p_holm']:.3f} |"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
