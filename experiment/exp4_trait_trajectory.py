#!/usr/bin/env python3
"""Exp 4 -- per-trait predicted-score trajectory vs # DPO questions.

For a grid of n (OCEAN DPO questions, sampled exactly as the sweep), re-train an
adapter and read the model's predicted IPIP trait score on the 1..5 scale:

    E[r]_item   = sum_r r * P_model(r | item)          (expected rating)
    keyed       = E[r] if item positively-keyed else (6 - E[r])
    trait_score = mean over the trait's items of keyed   (same recipe as score_ipip)

We log this for base and DPO, plus the person's actual IPIP trait score, so a
plot can show each trait's trajectory converging (or not) toward the person.

One person per process so two GPUs can run in parallel:
  CUDA_VISIBLE_DEVICES=6 python exp4_trait_trajectory.py --person Carlos_Guerrero
"""
import argparse, gc, os, types
import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pa_lib as PA
import pa_ipip_lib as IP
from data_ipip import score_ipip
from run_pa_experiment import load_base, train_adapter, job_seed

OUT = "/home/goutham/ocean/experiment_artifacts/pa_ipip/exp4"
RATINGS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def trait_scores(scores):
    """full 1..5 dists -> per-trait predicted score on 1..5 (keyed, like score_ipip)."""
    keyed = {k: [] for k in IP.TRAIT_KEYS}
    for iid, dist in scores.items():
        er = float(np.dot(dist, RATINGS))
        sign = IP.ITEM_SIGN[iid]
        keyed[IP.ITEM_TRAIT[iid]].append(er if sign > 0 else (6 - er))
    return {k: float(np.mean(v)) for k, v in keyed.items() if v}


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--base-model", default="allenai/OLMo-7B-SFT-hf")
    ap.add_argument("--ns", default="1,5,10,20,30,40,50,60,70,80,90,100")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--scratch", default="/tmp/exp4_scratch")
    ap.add_argument("--reload-every", type=int, default=12)
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    os.makedirs(OUT, exist_ok=True)

    people = [p for p in PA.list_people() if IP.load_ipip_person(p).answers]
    pi = people.index(args.person)            # keep seeds identical to the sweep
    op = PA.load_person(args.person)
    ip = IP.load_ipip_person(args.person)

    tok, base = load_base(args.base_model); base.eval()
    digit_ids = IP.digit_token_ids(tok)

    base_ts = trait_scores(IP.score_items(base, tok, ip.item_ids, digit_ids))
    actual = {k: v["average"] for k, v in score_ipip(ip.answers).items()}
    train_args = types.SimpleNamespace(scratch=args.scratch, epochs=args.epochs,
                                        lr=args.lr, beta=args.beta)
    rows, done = [], 0
    for n in ns:
        for b in range(args.reps):
            if args.reload_every > 0 and done and done % args.reload_every == 0:
                del base; gc.collect(); torch.cuda.empty_cache()
                _, base = load_base(args.base_model); base.eval()
            pairs = PA.sample_pairs(op, n, seed=job_seed(pi, n, b))
            peft = train_adapter(base, tok, pairs, train_args)
            ts = trait_scores(IP.score_items(peft, tok, ip.item_ids, digit_ids))
            base = peft.unload(); base.eval()
            for k in IP.TRAIT_KEYS:
                rows.append(dict(person=args.person, n=n, b=b, trait=k,
                                 model_score=ts[k], base_score=base_ts[k],
                                 person_actual=actual[k]))
            done += 1
            gc.collect(); torch.cuda.empty_cache()
        print(f"[{args.person}] done n={n} ({args.reps} reps)", flush=True)

    out = os.path.join(OUT, f"traj_{args.person}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
