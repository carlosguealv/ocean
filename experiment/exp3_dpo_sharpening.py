#!/usr/bin/env python3
"""Experiment 3 -- DPO sharpening / mass-redistribution.

Claim: DPO is a *relative* objective (raise chosen vs rejected); it does not
directly raise the absolute probability of the person's IPIP rating. So instead
of a coherent pull toward the rating, it sharpens / re-shuffles the 5-way digit
distribution -- helping some items, crushing others -- which is exactly the
asymmetric, tail-driven pattern we saw in the log metric.

Because the sweep discarded every adapter (save_strategy="no"), we must re-train
a few representative (person, n) cells to recover the FULL 1..5 distribution for
base and DPO. Reuses the exact training path (pa_lib.sample_pairs + job_seed +
train_adapter), so these are faithful reproductions of the swept models.

Per item we log base/dpo entropy, P(rating), argmax, the total-variation move of
the distribution, and whether that move was toward or away from the rating.
Aggregated, this separates "sharpened" (entropy drops) from "pulled toward the
person" (mass moves onto the rating).

Usage (one free GPU):
  CUDA_VISIBLE_DEVICES=6 python exp3_dpo_sharpening.py --reps 3 --ns 1,10,50,100
"""
import argparse, gc, os, types
import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pa_lib as PA
import pa_ipip_lib as IP
from run_pa_experiment import load_base, train_adapter, job_seed

PA_DIR = "/home/goutham/ocean/experiment_artifacts/pa_ipip"
OUT = os.path.join(PA_DIR, "exp3")
RATINGS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def entropy(dist):
    return float(-(dist * np.log(dist + 1e-12)).sum())


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="allenai/OLMo-7B-SFT-hf")
    ap.add_argument("--ns", default="1,10,50,100", help="comma list of n (DPO question counts)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--scratch", default="/tmp/exp3_scratch")
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    os.makedirs(OUT, exist_ok=True)

    people = [p for p in PA.list_people() if IP.load_ipip_person(p).answers]
    tok, base = load_base(args.base_model)
    base.eval()
    digit_ids = IP.digit_token_ids(tok)

    # base distributions once per person (clean base, before any training)
    base_dist = {}
    for name in people:
        p = IP.load_ipip_person(name)
        base_dist[name] = IP.score_items(base, tok, p.item_ids, digit_ids)

    train_args = types.SimpleNamespace(scratch=args.scratch, epochs=args.epochs,
                                       lr=args.lr, beta=args.beta)
    rows = []
    for pi, name in enumerate(people):
        op = PA.load_person(name)
        ip = IP.load_ipip_person(name)
        for n in ns:
            for b in range(args.reps):
                pairs = PA.sample_pairs(op, n, seed=job_seed(pi, n, b))
                peft = train_adapter(base, tok, pairs, train_args)
                dpo = IP.score_items(peft, tok, ip.item_ids, digit_ids)
                base = peft.unload(); base.eval()
                for iid in ip.item_ids:
                    db, dd = base_dist[name][iid], dpo[iid]
                    r = ip.answers[iid]
                    tv = 0.5 * float(np.abs(dd - db).sum())          # total-variation move
                    toward = int(dd[r - 1] > db[r - 1])              # mass moved onto the rating?
                    rows.append(dict(
                        person=name, n=n, b=b, item_id=iid, rating=r,
                        base_entropy=entropy(db), dpo_entropy=entropy(dd),
                        base_p_rating=float(db[r - 1]), dpo_p_rating=float(dd[r - 1]),
                        base_argmax=int(db.argmax()) + 1, dpo_argmax=int(dd.argmax()) + 1,
                        tv_move=tv, moved_toward=toward))
                gc.collect(); torch.cuda.empty_cache()
            print(f"  done {name} n={n} ({args.reps} reps)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp3_per_item.csv"), index=False)

    print("\n=== Experiment 3: sharpening vs pull-toward-person ===")
    g = (df.groupby(["person", "n"]).agg(
        base_H=("base_entropy", "mean"), dpo_H=("dpo_entropy", "mean"),
        dH=("dpo_entropy", lambda s: s.mean() - df.loc[s.index, "base_entropy"].mean()),
        tv=("tv_move", "mean"),
        pct_toward=("moved_toward", lambda s: 100 * s.mean()),
        argmax_changed=("dpo_argmax", lambda s: 100 * (s.values != df.loc[s.index, "base_argmax"].values).mean()),
        dp_rating=("dpo_p_rating", lambda s: s.mean() - df.loc[s.index, "base_p_rating"].mean()),
    ).reset_index())
    with pd.option_context("display.width", 220):
        print(g.round(4).to_string(index=False))
    g.to_csv(os.path.join(OUT, "exp3_summary.csv"), index=False)
    print("\nReading: dH<0 = DPO sharpened (lower entropy). pct_toward~50% with dp_rating~0")
    print("means mass re-shuffles without a coherent pull onto the person's rating.")
    print(f"wrote {OUT}/exp3_per_item.csv, exp3_summary.csv")


if __name__ == "__main__":
    main()
