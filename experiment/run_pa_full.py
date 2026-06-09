#!/usr/bin/env python3
"""Full IPIP-only DPO sweep worker.

For each assigned (person, n, b) job:
  1. sample n DPO preference pairs WITH REPLACEMENT from the person's answered
     OCEAN forced-choice items (pa_lib.sample_pairs -- sampling UNCHANGED),
  2. DPO-train a fresh LoRA adapter on the resident base model (train_adapter),
  3. score ONLY the person's IPIP-50 items under the adapted model, reading the
     full 5-way Likert distribution P[1..5] per item (pa_ipip_lib.score_items),
  4. log, per IPIP item, for BOTH base and DPO: P1..P5, the argmax answer (1..5),
     the model's expected rating E[r], and the person's actual rating,
  5. unload the adapter to restore the clean base for the next job.

There is NO KL, NO PA, NO OCEAN evaluation here. The preference data is only the
DPO training signal; the sole measurement is IPIP-50.

Sharding: launch one process per GPU with --shard-index/--num-shards (job-index
modulo). lambda runs forward; mms runs with --reverse (tail-first) to race. A job
is skipped if (person,n,b) already appears in ANY runs_shard*.csv in --out-dir
(re-scanned every job), so the two machines de-duplicate as their CSVs are synced.

Usage (single GPU, one shard):
  CUDA_VISIBLE_DEVICES=6 PYTHONNOUSERSITE=1 python run_pa_full.py \
      --shard-index 0 --num-shards 2 --reps 10 \
      --out-dir ../experiment_artifacts/pa_ipip_full --tag L
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import time
from pathlib import Path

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

hf_logging.set_verbosity_error()

RATINGS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
def make_jobs(people, reps: int, n_max: int):
    jobs = []
    for pi, person in enumerate(people):
        for n in range(1, n_max + 1):
            for b in range(reps):
                jobs.append((pi, person, n, b))
    return jobs


def load_done(out_dir: Path):
    """All (person,n,b) that already have a run-row in any runs_shard*.csv."""
    done = set()
    for rp in out_dir.glob("runs_shard*.csv"):
        try:
            with rp.open() as fh:
                for r in csv.DictReader(fh):
                    done.add((r["person"], int(r["n"]), int(r["b"])))
        except (OSError, KeyError, ValueError):
            continue
    return done


# --------------------------------------------------------------------------- #
# IPIP-50 trait scoring on predicted ratings (exactly score_ipip's recipe)
# --------------------------------------------------------------------------- #
def trait_scores_er(scores):
    """E[r]-based keyed trait score per scale: mean over the scale's items of
    (E[r]) if positively keyed else (6 - E[r])."""
    keyed = {k: [] for k in IP.TRAIT_KEYS}
    for iid, dist in scores.items():
        er = float(np.dot(dist, RATINGS))
        sign = IP.ITEM_SIGN[iid]
        keyed[IP.ITEM_TRAIT[iid]].append(er if sign > 0 else (6.0 - er))
    return {k: float(np.mean(v)) for k, v in keyed.items() if v}


def trait_scores_answer(scores):
    """Answer-based keyed trait score per scale, using argmax rating instead of E[r]."""
    keyed = {k: [] for k in IP.TRAIT_KEYS}
    for iid, dist in scores.items():
        ans = int(np.argmax(dist)) + 1
        sign = IP.ITEM_SIGN[iid]
        keyed[IP.ITEM_TRAIT[iid]].append(ans if sign > 0 else (6 - ans))
    return {k: float(np.mean(v)) for k, v in keyed.items() if v}


def degenerate(scores) -> bool:
    """OLMo-7B forward divergence guard: NaN, or every item ~uniform (all 0.2)."""
    for d in scores.values():
        if not np.all(np.isfinite(d)):
            return True
    return all(float(np.max(d)) < 0.2001 for d in scores.values())


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="allenai/OLMo-7B-SFT-hf")
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("../experiment_artifacts/pa_ipip_full"))
    ap.add_argument("--responses-dir", type=Path, default=PA.RESPONSES_DIR)
    ap.add_argument("--scratch", default="/tmp/pa_full_scratch")
    ap.add_argument("--reload-every", type=int, default=20,
                    help="hard-reload base from disk every N jobs (memory-leak guard)")
    ap.add_argument("--reverse", action="store_true",
                    help="process this shard's job list tail-first (mms races lambda)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap #jobs (0 = all)")
    ap.add_argument("--tag", default="", help="machine tag in output filenames (e.g. L / M)")
    args = ap.parse_args()

    # People with both OCEAN choices and IPIP answers, in the canonical order
    # that fixes job_seed indices (identical to the original sweep).
    people = [p for p in PA.list_people(args.responses_dir)
              if IP.load_ipip_person(p, args.responses_dir).answers]
    if not people:
        raise SystemExit(f"no usable response CSVs in {args.responses_dir}")
    print(f"[full] people: {', '.join(people)}", flush=True)

    op = {p: PA.load_person(p, args.responses_dir) for p in people}
    ip = {p: IP.load_ipip_person(p, args.responses_dir) for p in people}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{args.tag}{args.shard_index}"
    items_path = args.out_dir / f"items_shard{sid}.csv"
    runs_path = args.out_dir / f"runs_shard{sid}.csv"

    all_jobs = make_jobs(people, args.reps, args.n_max)
    my_jobs = [j for k, j in enumerate(all_jobs)
               if k % args.num_shards == args.shard_index]
    if args.reverse:
        my_jobs = my_jobs[::-1]
    if args.limit:
        my_jobs = my_jobs[: args.limit]
    print(f"[shard {sid}] {len(my_jobs)} candidate jobs "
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
        print(f"[shard {sid}] {p} user traits:      "
              + ", ".join(f"{k}={user_score[p][k]:.2f}" for k in IP.TRAIT_KEYS), flush=True)

    # ----- output files -----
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
        rows = PA.sample_pairs(p, n, seed=job_seed(pi, n, b))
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
        if n_done % 5 == 0 or n_done == 1:
            rate = (time.time() - t0) / n_done
            print(f"[shard {sid}] {n_done} done ({n_skipped} skipped)  "
                  f"last: {person} n={n} b={b} valid={valid}  "
                  f"{rate:.1f}s/job", flush=True)

        # periodic re-scan so we pick up jobs the other machine finished (synced in)
        if n_done % 10 == 0:
            done_set |= load_done(args.out_dir)

    item_f.close(); run_f.close()
    print(f"[shard {sid}] DONE: {n_done} run, {n_skipped} skipped -> {runs_path}", flush=True)


if __name__ == "__main__":
    main()
