#!/usr/bin/env python3
"""Experiment 1 -- Base-foothold hypothesis.

Claim: DPO can only amplify signal the base SFT model already has. Where the base
model's 5-way IPIP distribution is at chance (high entropy / low P(rating)), DPO
has no foothold to amplify, and that happens precisely on extreme (endpoint)
answers. Where the base already has signal, DPO helps.

Tests, per person:
  (a) base foothold vs answer extremity: corr( P_base(rating) , |rating-3| ) < 0,
      corr( base entropy , |rating-3| ) > 0  -- extreme answers are modelled worse.
  (b) foothold predicts adaptation: corr( P_base(rating) , linear PA ) -- items the
      base already half-knew are the ones DPO can move.
  (c) per-trait roll-up tying base fit + extremity + PA together.

Inputs: saved items_shard*.csv (p_chosen_base, p_chosen_dpo per item) + one cheap
base-only re-score per person to recover the full 5-way distribution (entropy,
argmax accuracy). NO training. Use --no-gpu to skip the re-score (drops entropy).
"""
import argparse, gc, glob, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pa_ipip_lib as IP

PA_DIR = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
OUT = os.path.join(PA_DIR, "exp1")
N_EVAL = 100  # adaptation measured at the top of the sweep


def base_distributions(people):
    """Re-score ONLY the base model (no training) -> per (person,item) full 1..5 dist."""
    import torch
    from run_pa_experiment import load_base
    tok, base = load_base("allenai/OLMo-7B-SFT-hf")
    base.eval()
    digit_ids = IP.digit_token_ids(tok)
    rows = []
    for name in people:
        p = IP.load_ipip_person(name)
        scores = IP.score_items(base, tok, p.item_ids, digit_ids)
        for iid in p.item_ids:
            dist = scores[iid]
            rating = p.answers[iid]
            ent = float(-(dist * np.log(dist + 1e-12)).sum())     # nats, max=ln5=1.609
            rows.append(dict(person=name, item_id=iid, rating=rating,
                             base_p_rating=float(dist[rating - 1]),
                             base_entropy=ent,
                             base_argmax=int(dist.argmax()) + 1,
                             base_correct=int(dist.argmax() + 1 == rating)))
    del base
    gc.collect(); torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gpu", action="store_true", help="skip base re-score (no entropy/accuracy)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    it = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(PA_DIR, "items_shard*.csv"))],
                   ignore_index=True).drop_duplicates(subset=["person", "n", "b", "item_id"], keep="first")
    people = sorted(it["person"].unique())

    # per-item linear PA at N_EVAL (mean over reps) + saved base prob on the rating
    sub = it[it["n"] == N_EVAL].copy()
    sub["lin"] = sub["p_chosen_dpo"] - sub["p_chosen_base"]
    per_item = (sub.groupby(["person", "item_id", "trait"])
                .agg(p_base_saved=("p_chosen_base", "mean"),
                     p_dpo=("p_chosen_dpo", "mean"),
                     lin_pa=("lin", "mean")).reset_index())

    # answer extremity (|rating-3|, 0..2) from the responses
    ext = []
    for name in people:
        p = IP.load_ipip_person(name)
        for iid, r in p.answers.items():
            ext.append(dict(person=name, item_id=iid, rating=r, extremity=abs(r - 3)))
    per_item = per_item.merge(pd.DataFrame(ext), on=["person", "item_id"], how="left")

    if not args.no_gpu:
        bd = base_distributions(people)
        per_item = per_item.merge(bd.drop(columns=["rating"]), on=["person", "item_id"], how="left")

    per_item.to_csv(os.path.join(OUT, "exp1_per_item.csv"), index=False)

    print("=== Experiment 1: base foothold ===")
    for name in people:
        d = per_item[per_item["person"] == name]
        print(f"\n{name}  (n_items={len(d)})")
        # (a) extremity vs base fit
        r1, p1 = stats.spearmanr(d["extremity"], d["p_base_saved"])
        print(f"  (a) corr(extremity, P_base(rating))         rho={r1:+.3f} p={p1:.2e}  [expect <0]")
        if "base_entropy" in d:
            r2, p2 = stats.spearmanr(d["extremity"], d["base_entropy"])
            r3, p3 = stats.spearmanr(d["extremity"], d["base_correct"])
            print(f"      corr(extremity, base_entropy)           rho={r2:+.3f} p={p2:.2e}  [expect >0]")
            print(f"      corr(extremity, base_argmax_correct)    rho={r3:+.3f} p={p3:.2e}  [expect <0]")
            print(f"      base argmax accuracy = {d['base_correct'].mean()*100:.0f}%   mean entropy = {d['base_entropy'].mean():.3f}/{np.log(5):.3f}")
        # (b) foothold predicts adaptation
        r4, p4 = stats.spearmanr(d["p_base_saved"], d["lin_pa"])
        print(f"  (b) corr(P_base(rating), linear PA)          rho={r4:+.3f} p={p4:.2e}")

    # (c) per-trait roll-up
    print("\n=== (c) per-trait: extremity, base fit, adaptation ===")
    agg = (per_item.groupby(["person", "trait"])
           .agg(extremity=("extremity", "mean"), p_base=("p_base_saved", "mean"),
                lin_pa=("lin_pa", "mean")).reset_index())
    if "base_entropy" in per_item:
        ent = per_item.groupby(["person", "trait"])["base_entropy"].mean().reset_index()
        agg = agg.merge(ent, on=["person", "trait"])
    agg.to_csv(os.path.join(OUT, "exp1_per_trait.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(agg.round(3).to_string(index=False))

    # plot: extremity vs base foothold, coloured by person; point size ~ |linear PA|
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(people):
        d = per_item[per_item["person"] == name]
        ax.scatter(d["extremity"] + (np.random.rand(len(d)) - 0.5) * 0.12, d["p_base_saved"],
                   s=20 + 800 * d["lin_pa"].clip(lower=0), alpha=0.6, label=name, color=f"C{i}")
    ax.axhline(0.2, color="k", ls="--", lw=0.8, label="chance (0.20)")
    ax.set_xlabel("answer extremity  |rating - 3|  (0=neutral, 2=endpoint)")
    ax.set_ylabel("base P(person's rating)  -- the foothold")
    ax.set_title("Exp 1: base foothold collapses to chance on extreme answers\n(point size ∝ positive linear PA)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp1_foothold.png"), dpi=130)
    print(f"\nwrote {OUT}/exp1_per_item.csv, exp1_per_trait.csv, exp1_foothold.png")


if __name__ == "__main__":
    main()
