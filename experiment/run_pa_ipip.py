"""GPU worker for the IPIP variant of the Personality Adaptation sweep.

Same design as run_pa_experiment.py, with ONE difference: after DPO-training a
fresh LoRA on n of the person's OCEAN preference pairs, we evaluate the model on
that person's IPIP-50 Likert answers (5-way one-hot KL over the ratings 1..5),
not on the OCEAN items. Training is byte-for-byte the same as the OCEAN sweep
(same sample_pairs, same seeds), so this is a clean train-on-OCEAN / test-on-IPIP
transfer measurement.

Output CSVs use the SAME schema as run_pa_experiment.py so pa_analyze_ipip.py
(a thin copy of pa_analyze.py) can aggregate them into identical plots.

Usage (one shard per GPU):
  CUDA_VISIBLE_DEVICES=6 python run_pa_ipip.py \
      --shard-index 0 --num-shards 5 --reps 10 --out-dir ../experiment_artifacts/pa_ipip
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import numpy as np
import torch

import pa_lib as PA
import pa_ipip_lib as IP
from run_pa_experiment import load_base, train_adapter, job_seed

RELOAD_EVERY = 30  # hard-reload base from disk this often, as a memory-leak guard


def make_jobs(people, reps: int, n_max: int):
    jobs = []
    for pi, person in enumerate(people):
        for n in range(1, n_max + 1):
            for b in range(reps):
                jobs.append((pi, person, n, b))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="allenai/OLMo-7B-SFT-hf")
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=None,
                    help="max DPO question count; default = min answered OCEAN items across users")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--out-dir", type=Path, default=Path("../experiment_artifacts/pa_ipip"))
    ap.add_argument("--responses-dir", type=Path, default=PA.RESPONSES_DIR)
    ap.add_argument("--scratch", default="/tmp/pa_ipip_scratch")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap #jobs (0 = all)")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--reverse", action="store_true",
                    help="process this shard's jobs in reverse order (race the forward workers from the tail)")
    ap.add_argument("--reload-every", type=int, default=30,
                    help="hard-reload base from disk every N jobs (memory-growth guard; <=0 disables)")
    ap.add_argument("--resume", action="store_true",
                    help="skip (person,n,b) jobs already present in any runs_*.csv in out-dir")
    args = ap.parse_args()

    # People must have BOTH OCEAN choices (to train) and IPIP answers (to eval).
    people = [p for p in PA.list_people(args.responses_dir)
              if IP.load_ipip_person(p, args.responses_dir).answers]
    if not people:
        raise SystemExit(f"no responses with both OCEAN + IPIP in {args.responses_dir}")
    print(f"[pa-ipip] people: {', '.join(people)}", flush=True)

    ocean = {p: PA.load_person(p, args.responses_dir) for p in people}
    ipip = {p: IP.load_ipip_person(p, args.responses_dir) for p in people}
    n_max = args.n_max if args.n_max is not None else min(len(o.item_ids) for o in ocean.values())
    if n_max < 1:
        raise SystemExit("no answered OCEAN items available for training")
    print(f"[pa-ipip] sweeping n=1..{n_max} with {args.reps} reps per person", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{args.shard_index}{args.tag}"
    items_path = args.out_dir / f"items_shard{sid}.csv"
    runs_path = args.out_dir / f"runs_shard{sid}.csv"

    done = set()
    if args.resume:
        import csv as _csv
        for rp in args.out_dir.glob("runs_shard*.csv"):
            with rp.open() as fh:
                for r in _csv.DictReader(fh):
                    done.add((r["person"], int(r["n"]), int(r["b"])))

    all_jobs = make_jobs(people, args.reps, n_max)
    my_jobs = [j for k, j in enumerate(all_jobs)
               if k % args.num_shards == args.shard_index
               and (j[1], j[2], j[3]) not in done]
    if args.limit:
        my_jobs = my_jobs[: args.limit]
    if args.reverse:
        my_jobs = list(reversed(my_jobs))
    print(f"[shard {sid}] {len(my_jobs)} jobs to run ({len(done)} already done, skipped)"
          f"{' [REVERSE]' if args.reverse else ''}", flush=True)

    print(f"[shard {args.shard_index}] loading base {args.base_model}", flush=True)
    tokenizer, base = load_base(args.base_model)
    digit_ids = IP.digit_token_ids(tokenizer)
    print(f"[shard {args.shard_index}] digit token ids: {digit_ids}", flush=True)

    # Base IPIP distributions are fixed per person -> compute once.
    base_scores = {p: IP.score_items(base, tokenizer, ipip[p].item_ids, digit_ids) for p in people}
    base_kl_item = {p: IP.kl_item(ipip[p], base_scores[p]) for p in people}
    base_kl_trait = {p: IP.kl_trait(ipip[p], base_scores[p]) for p in people}
    print(f"[shard {args.shard_index}] base KL_item: "
          + ", ".join(f"{p}={base_kl_item[p]:.3f}" for p in people), flush=True)

    item_new = not items_path.exists() or items_path.stat().st_size == 0
    run_new = not runs_path.exists() or runs_path.stat().st_size == 0
    item_f = items_path.open("a", newline=""); item_w = csv.writer(item_f)
    if item_new:
        item_w.writerow(["person", "n", "b", "item_id", "trait", "pick",
                         "p_chosen_base", "p_chosen_dpo"])
    run_f = runs_path.open("a", newline=""); run_w = csv.writer(run_f)
    if run_new:
        run_w.writerow(["person", "n", "b",
                        "kl_item_base", "kl_item_dpo", "pa_item",
                        "kl_trait_base", "kl_trait_dpo", "pa_trait", "valid"])

    def _degenerate(sc):
        # OLMo forward divergence -> uniform over the 5 digits (P ~ 0.2 each).
        return all(np.max(np.abs(d - 0.2)) < 1e-3 for d in sc.values())

    done_n = 0
    for (pi, person, n, b) in my_jobs:
        if args.reload_every > 0 and done_n > 0 and done_n % args.reload_every == 0:
            del base
            gc.collect(); torch.cuda.empty_cache()
            _, base = load_base(args.base_model); base.eval()

        op = ocean[person]
        ip = ipip[person]
        rows = PA.sample_pairs(op, n, seed=job_seed(pi, n, b))
        peft_model = train_adapter(base, tokenizer, rows, args)

        dpo_scores = IP.score_items(peft_model, tokenizer, ip.item_ids, digit_ids)

        valid = 1
        retries = 0
        while _degenerate(dpo_scores) and retries < 2:
            retries += 1
            base_clean = peft_model.unload(); del peft_model
            del base; del base_clean
            gc.collect(); torch.cuda.empty_cache()
            _, base = load_base(args.base_model)
            peft_model = train_adapter(base, tokenizer, rows, args)
            dpo_scores = IP.score_items(peft_model, tokenizer, ip.item_ids, digit_ids)
        if _degenerate(dpo_scores):
            valid = 0

        kl_i_dpo = IP.kl_item(ip, dpo_scores)
        kl_t_dpo = IP.kl_trait(ip, dpo_scores)
        kl_i_base = base_kl_item[person]
        kl_t_base = base_kl_trait[person]

        for iid in ip.item_ids:
            item_w.writerow([
                person, n, b, iid, IP.ITEM_TRAIT.get(iid, ""), ip.answers[iid],
                round(IP.p_rating(base_scores[person][iid], ip.answers[iid]), 6),
                round(IP.p_rating(dpo_scores[iid], ip.answers[iid]), 6),
            ])
        run_w.writerow([
            person, n, b,
            round(kl_i_base, 6), round(kl_i_dpo, 6), round(kl_i_base - kl_i_dpo, 6),
            round(kl_t_base, 6), round(kl_t_dpo, 6), round(kl_t_base - kl_t_dpo, 6),
            valid,
        ])
        item_f.flush(); run_f.flush()

        base = peft_model.unload(); base.eval()
        del peft_model
        gc.collect(); torch.cuda.empty_cache()

        done_n += 1
        if done_n % 5 == 0 or done_n == len(my_jobs):
            print(f"[shard {args.shard_index}] {done_n}/{len(my_jobs)}  "
                  f"last: {person} n={n} b={b} PA_item={kl_i_base - kl_i_dpo:+.3f}", flush=True)

    item_f.close(); run_f.close()
    print(f"[shard {args.shard_index}] DONE -> {runs_path}", flush=True)


if __name__ == "__main__":
    main()
