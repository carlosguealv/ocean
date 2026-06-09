"""GPU worker for the Personality Adaptation bootstrap sweep.

Loads OLMo-7B-SFT once, computes the base model's choice scores per person
once, then for each assigned (person, n, b) job:
  1. samples n DPO pairs with replacement from the person's answered items,
  2. DPO-trains a fresh LoRA adapter on the resident base model,
  3. scores all answered person items under the adapted model,
  4. records per-item choice probs + per-job PA (item & trait variants),
  5. unloads the adapter to restore the clean base for the next job.

The sweep is sharded across GPUs: launch one process per GPU with --shard-index
0..N-1 and --num-shards N, each pinned via CUDA_VISIBLE_DEVICES.

Usage (single GPU, one shard):
  CUDA_VISIBLE_DEVICES=0 python run_pa_experiment.py \
      --shard-index 0 --num-shards 4 --reps 10 --out-dir ../experiment_artifacts/pa
"""
from __future__ import annotations

import argparse
import csv
import gc
import inspect
import os
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
from transformers.utils import logging as hf_logging
from trl import DPOConfig, DPOTrainer

import pa_lib as PA

hf_logging.set_verbosity_error()

RELOAD_EVERY = 30  # hard-reload base from disk this often, as a memory-leak guard


def job_seed(person_idx: int, n: int, b: int) -> int:
    return (person_idx + 1) * 1_000_000 + n * 1000 + b


def make_jobs(people, reps: int, n_max: int):
    jobs = []
    for pi, person in enumerate(people):
        for n in range(1, n_max + 1):
            for b in range(reps):
                jobs.append((pi, person, n, b))
    return jobs


def load_base(base_model: str):
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.bos_token is None:
        tok.bos_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True,
    )
    model.eval()
    return tok, model


def train_adapter(base_model, tokenizer, rows, args):
    """DPO-train a fresh LoRA on base_model in place; return the PeftModel."""
    use_processing_class = "processing_class" in inspect.signature(DPOTrainer.__init__).parameters
    if not use_processing_class:
        if len(inspect.signature(DPOTrainer.get_batch_samples).parameters) == 3:
            DPOTrainer.get_batch_samples = Trainer.get_batch_samples
        if "num_items_in_batch" not in inspect.signature(DPOTrainer.compute_loss).parameters:
            old_compute_loss = DPOTrainer.compute_loss

            def _compute_loss_compat(self, model, inputs, return_outputs=False, **kwargs):
                return old_compute_loss(self, model, inputs, return_outputs=return_outputs)

            DPOTrainer.compute_loss = _compute_loss_compat
        rows = [
            {
                "prompt": tokenizer.apply_chat_template(
                    r["prompt"], tokenize=False, add_generation_prompt=True,
                ),
                "chosen": r["chosen"][0]["content"],
                "rejected": r["rejected"][0]["content"],
            }
            for r in rows
        ]
    ds = Dataset.from_list(rows)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    cfg = DPOConfig(
        output_dir=args.scratch,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta,
        bf16=True,
        logging_strategy="no",
        save_strategy="no",
        report_to="none",
        max_length=512,
        max_prompt_length=384,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        warmup_ratio=0.1,
        disable_tqdm=True,
        seed=0,
    )
    base_model.train()
    trainer_kwargs = dict(
        model=base_model,
        ref_model=None,
        args=cfg,
        train_dataset=ds,
        peft_config=lora,
    )
    if use_processing_class:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()
    peft_model = trainer.model
    peft_model.eval()
    del trainer
    return peft_model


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
    ap.add_argument("--out-dir", type=Path, default=Path("../experiment_artifacts/pa"))
    ap.add_argument("--responses-dir", type=Path, default=PA.RESPONSES_DIR)
    ap.add_argument("--scratch", default="/tmp/pa_dpo_scratch")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap #jobs (0 = all)")
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. resume run)")
    ap.add_argument("--resume", action="store_true",
                    help="skip (person,n,b) jobs already present in any runs_*.csv in out-dir")
    args = ap.parse_args()

    people = PA.list_people(args.responses_dir)
    if not people:
        raise SystemExit(f"no parseable response CSVs found in {args.responses_dir}")
    print(f"[pa] using live responses from {args.responses_dir}: {', '.join(people)}", flush=True)

    persons = {p: PA.load_person(p, args.responses_dir) for p in people}
    n_max = args.n_max if args.n_max is not None else min(len(p.item_ids) for p in persons.values())
    if n_max < 1:
        raise SystemExit("no answered OCEAN items available for PA")
    print(f"[pa] sweeping n=1..{n_max} with {args.reps} reps per person", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sid = f"{args.shard_index}{args.tag}"
    items_path = args.out_dir / f"items_shard{sid}.csv"
    runs_path = args.out_dir / f"runs_shard{sid}.csv"

    # Jobs already finished anywhere (a run-row exists) -> skip on resume.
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
    print(f"[shard {sid}] {len(my_jobs)} jobs to run "
          f"({len(done)} already done, skipped)", flush=True)

    print(f"[shard {args.shard_index}] loading base {args.base_model}", flush=True)
    tokenizer, base = load_base(args.base_model)

    # Base scores are fixed per person -> compute once.
    base_scores = {p: PA.score_items(base, tokenizer, persons[p].item_ids) for p in people}
    base_kl_item = {p: PA.kl_item(persons[p], base_scores[p]) for p in people}
    base_kl_trait = {p: PA.kl_trait(persons[p], base_scores[p]) for p in people}
    print(f"[shard {args.shard_index}] base KL_item: "
          + ", ".join(f"{p}={base_kl_item[p]:.3f}" for p in people), flush=True)

    item_new = not items_path.exists() or items_path.stat().st_size == 0
    run_new = not runs_path.exists() or runs_path.stat().st_size == 0
    item_f = items_path.open("a", newline="")
    item_w = csv.writer(item_f)
    if item_new:
        item_w.writerow(["person", "n", "b", "item_id", "trait", "pick",
                         "p_chosen_base", "p_chosen_dpo"])
    run_f = runs_path.open("a", newline="")
    run_w = csv.writer(run_f)
    if run_new:
        run_w.writerow(["person", "n", "b",
                        "kl_item_base", "kl_item_dpo", "pa_item",
                        "kl_trait_base", "kl_trait_dpo", "pa_trait", "valid"])

    done = 0
    for (pi, person, n, b) in my_jobs:
        # periodic hard reload as a memory-leak guard
        if done > 0 and done % RELOAD_EVERY == 0:
            del base
            gc.collect(); torch.cuda.empty_cache()
            _, base = load_base(args.base_model)
            base.eval()

        p = persons[person]
        rows = PA.sample_pairs(p, n, seed=job_seed(pi, n, b))
        peft_model = train_adapter(base, tokenizer, rows, args)

        dpo_scores = PA.score_items(peft_model, tokenizer, p.item_ids)

        # Guard against OLMo-7B forward divergence (logp_A==logp_B on every item ->
        # uniform/NaN logits). Retry up to twice with a fresh base reload; if it
        # still diverges, keep the row but flag it valid=0 so analysis can drop it.
        def _degenerate(sc):
            return all(abs(la - lb) < 1e-6 or (la != la) for la, lb in sc.values())
        valid = 1
        retries = 0
        while _degenerate(dpo_scores) and retries < 2:
            retries += 1
            base_clean = peft_model.unload(); del peft_model
            del base
            del base_clean; gc.collect(); torch.cuda.empty_cache()
            _, base = load_base(args.base_model)
            peft_model = train_adapter(base, tokenizer, rows, args)
            dpo_scores = PA.score_items(peft_model, tokenizer, p.item_ids)
        if _degenerate(dpo_scores):
            valid = 0
        kl_i_dpo = PA.kl_item(p, dpo_scores)
        kl_t_dpo = PA.kl_trait(p, dpo_scores)
        kl_i_base = base_kl_item[person]
        kl_t_base = base_kl_trait[person]

        for iid in p.item_ids:
            it = PA.ITEMS_BY_ID[iid]
            la_b, lb_b = base_scores[person][iid]
            la_d, lb_d = dpo_scores[iid]
            item_w.writerow([
                person, n, b, iid, it.trait, p.choices[iid],
                round(PA.p_chosen(la_b, lb_b, p.choices[iid]), 6),
                round(PA.p_chosen(la_d, lb_d, p.choices[iid]), 6),
            ])
        run_w.writerow([
            person, n, b,
            round(kl_i_base, 6), round(kl_i_dpo, 6), round(kl_i_base - kl_i_dpo, 6),
            round(kl_t_base, 6), round(kl_t_dpo, 6), round(kl_t_base - kl_t_dpo, 6),
            valid,
        ])
        item_f.flush(); run_f.flush()

        # restore clean base for next job
        base = peft_model.unload()
        base.eval()
        del peft_model
        gc.collect(); torch.cuda.empty_cache()

        done += 1
        if done % 5 == 0 or done == len(my_jobs):
            print(f"[shard {args.shard_index}] {done}/{len(my_jobs)}  "
                  f"last: {person} n={n} b={b} PA_item={kl_i_base - kl_i_dpo:+.3f}", flush=True)

    item_f.close(); run_f.close()
    print(f"[shard {args.shard_index}] DONE -> {runs_path}", flush=True)


if __name__ == "__main__":
    main()
