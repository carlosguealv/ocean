#!/usr/bin/env python3
"""Opposite-preference ("anti-preference") DPO baseline worker.

This is the OPPOSITE-MODEL companion to run_pa_full.py. It does NOT touch the
existing sweep. For each person it runs DPO at that person's *best n* (read from
the existing merged_runs.csv -- the n with the smallest avg |gap| of the DPO
model's IPIP-50 E[r] trait scores to the person's actual IPIP-50 scores, exactly
the definition plot_best_model_bars.py computes), but trains on the OPPOSITE of
the person's preferences: for every sampled forced-choice pair we swap
chosen <-> rejected, so DPO is pushed toward the option the person did NOT pick.

Everything else is identical to run_pa_full.py:
  * same canonical people order (fixes job_seed person indices),
  * same sampling WITH REPLACEMENT and same job_seed(pi, n, b) seeds,
  * same DPO training config (train_adapter) and same IPIP-50 scoring,
  * same output schema (so verify_smoke.py validates it unchanged).

Only two things differ from run_pa_full.py:
  1. jobs are restricted to (person, best_n[person], b) for b in 0..reps-1,
  2. chosen/rejected are flipped in the preference rows (sample_pairs_opposite).

Output goes to a SEPARATE --out-dir (default ../experiment_artifacts/pa_ipip_opp)
with an "opp" tag in the filenames, so the original pa_ipip_full results are left
completely intact.

Sharding mirrors run_pa_full.py: launch one process per GPU with
--shard-index/--num-shards (job-index modulo). The full opposite sweep is tiny
(2 people x best-n x 10 reps = 20 jobs).

--preference selects what to train on at the best n:
  * opposite (default) -- flip chosen<->rejected (the anti-preference baseline),
  * normal             -- the person's real preferences (PA.sample_pairs).
This lets the same best-n worker produce both the normal and the opposite model
at any learning rate (--lr), e.g. for a higher-LR comparison sweep.

Usage (single GPU, one shard):
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 python run_pa_opp.py \
      --shard-index 0 --num-shards 2 --reps 10 --lr 1e-4 --preference normal \
      --out-dir ../experiment_artifacts/pa_ipip_hilr/lr1e4_normal --tag norm
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import numpy as np
import torch
from transformers.utils import logging as hf_logging

import pa_lib as PA
import pa_ipip_lib as IP
from data_ipip import score_ipip
from run_pa_experiment import load_base, train_adapter, job_seed
# reuse the EXACT scoring/guard helpers + schema writer from the normal worker
from run_pa_full import (
    RATINGS,
    trait_scores_er,
    trait_scores_answer,
    degenerate,
    load_done,
)

hf_logging.set_verbosity_error()


# --------------------------------------------------------------------------- #
# OPPOSITE preference sampling: identical draw to PA.sample_pairs, chosen<->rejected
# --------------------------------------------------------------------------- #
def sample_pairs_opposite(person: PA.Person, n: int, seed: int) -> List[dict]:
    """Draw the SAME n item_ids (same seed, same with-replacement draw) as
    PA.sample_pairs, but build the OPPOSITE preference: chosen = the option the
    person did NOT pick, rejected = the option they did pick.

    This is the only behavioral difference from PA.sample_pairs (pa_lib.py:161-162):
    there chosen = person's pick, rejected = the other option; here they swap.
    """
    rng = np.random.default_rng(seed)
    ids = person.item_ids
    drawn = rng.choice(ids, size=n, replace=True)
    rows = []
    for iid in drawn:
        it = PA.ITEMS_BY_ID[iid]
        pick = person.choices[iid]
        picked = it.option_A if pick == "A" else it.option_B
        other = it.option_B if pick == "A" else it.option_A
        # FLIP: train toward the option the person did NOT choose
        chosen = other
        rejected = picked
        folded = f"{PA.DPO_SYSTEM}\n\nScenario: {it.scenario_prompt}"
        rows.append({
            "prompt":   [{"role": "user", "content": folded}],
            "chosen":   [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return rows


# --------------------------------------------------------------------------- #
# Best n per person, read from an existing merged_runs.csv (no retraining).
# Same definition as plot_best_model_bars.py: the n whose mean (over its reps)
# average |dpo_er - user| gap (averaged over the 5 traits) is smallest.
# --------------------------------------------------------------------------- #
def best_n_per_person(merged_runs: Path) -> Dict[str, int]:
    traits = IP.TRAIT_KEYS
    rows = [r for r in csv.DictReader(merged_runs.open()) if r.get("valid") == "1"]
    people = sorted({r["person"] for r in rows})
    best = {}
    for person in people:
        prows = [r for r in rows if r["person"] == person]
        user = {t: float(prows[0][f"user_{t}"]) for t in traits}
        by_n: Dict[int, list] = {}
        for r in prows:
            by_n.setdefault(int(r["n"]), []).append(r)

        def row_gap(r):
            return np.mean([abs(float(r[f"dpo_er_{t}"]) - user[t]) for t in traits])

        def n_mean_gap(n):
            return float(np.mean([row_gap(r) for r in by_n[n]]))

        best[person] = int(min(by_n, key=n_mean_gap))
    return best


def make_opp_jobs(people, best_n: Dict[str, int], reps: int):
    """Jobs only at each person's best n. Person index (pi) and the (n, b) tuple
    feed job_seed exactly as in the full sweep, so the with-replacement draw is
    identical -- only chosen/rejected are flipped downstream."""
    jobs = []
    for pi, person in enumerate(people):
        n = best_n[person]
        for b in range(reps):
            jobs.append((pi, person, n, b))
    return jobs


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="allenai/OLMo-7B-SFT-hf")
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("../experiment_artifacts/pa_ipip_opp"))
    ap.add_argument("--best-n-source", type=Path,
                    default=Path("../experiment_artifacts/pa_ipip_full/merged_runs.csv"),
                    help="existing merged_runs.csv to read best n per person from")
    ap.add_argument("--responses-dir", type=Path, default=PA.RESPONSES_DIR)
    ap.add_argument("--scratch", default="/tmp/pa_opp_scratch")
    ap.add_argument("--reload-every", type=int, default=20,
                    help="hard-reload base from disk every N jobs (memory-leak guard)")
    ap.add_argument("--reverse", action="store_true",
                    help="process this shard's job list tail-first")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap #jobs (0 = all)")
    ap.add_argument("--tag", default="opp", help="tag in output filenames")
    ap.add_argument("--preference", choices=["normal", "opposite"], default="opposite",
                    help="'opposite' (default) flips chosen<->rejected (anti-pref); "
                         "'normal' trains on the person's real preferences")
    args = ap.parse_args()

    # which preference builder to use at the single sampling call site below
    sampler = PA.sample_pairs if args.preference == "normal" else sample_pairs_opposite

    # Same canonical order as run_pa_full.py -> identical job_seed person indices.
    people = [p for p in PA.list_people(args.responses_dir)
              if IP.load_ipip_person(p, args.responses_dir).answers]
    if not people:
        raise SystemExit(f"no usable response CSVs in {args.responses_dir}")

    best_n = best_n_per_person(args.best_n_source)
    missing = [p for p in people if p not in best_n]
    if missing:
        raise SystemExit(f"no best-n found in {args.best_n_source} for: {missing}")
    print(f"[opp] people: {', '.join(people)}", flush=True)
    print(f"[opp] preference={args.preference}  lr={args.lr}  beta={args.beta}", flush=True)
    print(f"[opp] best n per person (from {args.best_n_source}): "
          + ", ".join(f"{p}={best_n[p]}" for p in people), flush=True)

    op = {p: PA.load_person(p, args.responses_dir) for p in people}
    ip = {p: IP.load_ipip_person(p, args.responses_dir) for p in people}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{args.tag}{args.shard_index}"
    items_path = args.out_dir / f"items_shard{sid}.csv"
    runs_path = args.out_dir / f"runs_shard{sid}.csv"

    all_jobs = make_opp_jobs(people, best_n, args.reps)
    my_jobs = [j for k, j in enumerate(all_jobs)
               if k % args.num_shards == args.shard_index]
    if args.reverse:
        my_jobs = my_jobs[::-1]
    if args.limit:
        my_jobs = my_jobs[: args.limit]
    print(f"[shard {sid}] {len(my_jobs)} candidate OPPOSITE jobs "
          f"(reverse={args.reverse}, num_shards={args.num_shards})", flush=True)

    print(f"[shard {sid}] loading base {args.base_model}", flush=True)
    tok, base = load_base(args.base_model)
    digit_ids = IP.digit_token_ids(tok)

    # Base IPIP distributions are constant per person -> compute once on clean base.
    base_dist = {p: IP.score_items(base, tok, ip[p].item_ids, digit_ids) for p in people}
    base_er = {p: trait_scores_er(base_dist[p]) for p in people}
    base_ans = {p: trait_scores_answer(base_dist[p]) for p in people}
    user_score = {p: {k: v["average"] for k, v in score_ipip(ip[p].answers).items()}
                  for p in people}
    for p in people:
        print(f"[shard {sid}] {p} base E[r] traits: "
              + ", ".join(f"{k}={base_er[p][k]:.2f}" for k in IP.TRAIT_KEYS), flush=True)

    # ----- output files (same schema as run_pa_full.py) -----
    item_new = not items_path.exists() or items_path.stat().st_size == 0
    run_new = not runs_path.exists() or runs_path.stat().st_size == 0
    item_f = items_path.open("a", newline="")
    item_w = csv.writer(item_f)
    if item_new:
        item_w.writerow(
            ["person", "n", "b", "item_id", "trait", "sign", "rating",
             "base_p1", "base_p2", "base_p3", "base_p4", "base_p5", "base_ans", "base_Er",
             "dpo_p1", "dpo_p2", "dpo_p3", "dpo_p4", "dpo_p5", "dpo_ans", "dpo_Er",
             "valid"])
    run_f = runs_path.open("a", newline="")
    run_w = csv.writer(run_f)
    if run_new:
        hdr = ["person", "n", "b", "valid"]
        for k in IP.TRAIT_KEYS:
            hdr += [f"user_{k}", f"base_er_{k}", f"dpo_er_{k}",
                    f"base_ans_{k}", f"dpo_ans_{k}"]
        run_w.writerow(hdr)

    done_set = load_done(args.out_dir)
    n_done = 0
    n_skipped = 0
    t0 = time.time()
    for (pi, person, n, b) in my_jobs:
        if (person, n, b) in done_set:
            n_skipped += 1
            continue

        # periodic hard reload as a memory-leak guard
        if n_done > 0 and n_done % args.reload_every == 0:
            del base
            gc.collect(); torch.cuda.empty_cache()
            _, base = load_base(args.base_model); base.eval()

        p = op[person]
        # normal = person's real preferences; opposite = same draw (same seed) but
        # chosen<->rejected flipped. Selected once via --preference above.
        rows = sampler(p, n, seed=job_seed(pi, n, b))
        peft = train_adapter(base, tok, rows, args)
        dpo = IP.score_items(peft, tok, ip[person].item_ids, digit_ids)

        # divergence guard: retry up to twice with a fresh base reload
        valid = 1
        retries = 0
        while degenerate(dpo) and retries < 2:
            retries += 1
            base = peft.unload(); del peft
            del base
            gc.collect(); torch.cuda.empty_cache()
            _, base = load_base(args.base_model); base.eval()
            peft = train_adapter(base, tok, rows, args)
            dpo = IP.score_items(peft, tok, ip[person].item_ids, digit_ids)
        if degenerate(dpo):
            valid = 0

        dpo_er = trait_scores_er(dpo)
        dpo_ans = trait_scores_answer(dpo)

        person_ratings = ip[person].answers
        for iid in ip[person].item_ids:
            db, dd = base_dist[person][iid], dpo[iid]
            er_b = float(np.dot(db, RATINGS))
            er_d = float(np.dot(dd, RATINGS))
            item_w.writerow(
                [person, n, b, iid, IP.ITEM_TRAIT[iid], IP.ITEM_SIGN[iid],
                 person_ratings[iid]]
                + [round(float(x), 6) for x in db]
                + [int(np.argmax(db)) + 1, round(er_b, 6)]
                + [round(float(x), 6) for x in dd]
                + [int(np.argmax(dd)) + 1, round(er_d, 6)]
                + [valid])

        run_row = [person, n, b, valid]
        for k in IP.TRAIT_KEYS:
            run_row += [round(user_score[person][k], 6),
                        round(base_er[person][k], 6), round(dpo_er.get(k, float("nan")), 6),
                        round(base_ans[person][k], 6), round(dpo_ans.get(k, float("nan")), 6)]
        run_w.writerow(run_row)
        item_f.flush(); run_f.flush()
        done_set.add((person, n, b))

        # restore clean base for next job
        base = peft.unload(); base.eval()
        del peft
        gc.collect(); torch.cuda.empty_cache()

        n_done += 1
        rate = (time.time() - t0) / n_done
        print(f"[shard {sid}] {n_done} done ({n_skipped} skipped)  "
              f"last: {person} n={n} b={b} valid={valid}  "
              f"{rate:.1f}s/job", flush=True)

    item_f.close(); run_f.close()
    print(f"[shard {sid}] DONE: {n_done} run, {n_skipped} skipped -> {runs_path}", flush=True)


if __name__ == "__main__":
    main()
