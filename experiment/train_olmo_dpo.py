"""DPO-train allenai/OLMo-7B-SFT-hf on one user's preference pairs.

LoRA adapter trained on rank-4 attention + MLP projections, bf16, beta=0.1.
After training, merge LoRA into the base weights and save a standalone model
directory we can pass straight to eval_ocean_olmo.py.

Usage:
  python train_olmo_dpo.py --user Carlos
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "experiment_artifacts"
DPO_DIR = ARTIFACTS / "dpo_jsonl"
OLMO_DIR = ARTIFACTS / "olmo"


def load_pref_dataset(user: str, tokenizer) -> Dataset:
    """Convert our JSONL pref pairs into TRL conversational DPO format.

    TRL DPOTrainer (>=0.15) accepts either 'standard' (prompt/chosen/rejected strings)
    or 'conversational' (lists of messages). We use the conversational form so the
    OLMo chat template is applied automatically and matches eval time.
    """
    rows = []
    path = DPO_DIR / f"{user}.jsonl"
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        system_content = ""
        user_content = ""
        for m in ex["input"]["messages"]:
            if m["role"] == "system":
                system_content = m["content"]
            elif m["role"] == "user":
                user_content = m["content"]
        # OLMo template drops 'system'. Fold into user turn (matches eval).
        folded = f"{system_content}\n\nScenario: {user_content}" if system_content else user_content
        rows.append({
            "prompt":   [{"role": "user", "content": folded}],
            "chosen":   ex["preferred_output"],
            "rejected": ex["non_preferred_output"],
        })
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--base-model", default="allenai/OLMo-7B-SFT-hf")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    args = ap.parse_args()

    user_out = OLMO_DIR / f"{args.user}_dpo"
    user_out.mkdir(parents=True, exist_ok=True)
    merged_out = OLMO_DIR / f"{args.user}_merged"

    print(f"loading tokenizer/model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    ds = load_pref_dataset(args.user, tokenizer)
    print(f"train pairs: {len(ds)}")

    cfg = DPOConfig(
        output_dir=str(user_out),
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        max_length=512,
        max_prompt_length=384,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        warmup_ratio=0.1,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,           # PEFT: ref is base (LoRA disabled)
        args=cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.train()

    # Save adapter, then merge for clean eval-time loading.
    trainer.model.save_pretrained(str(user_out))
    tokenizer.save_pretrained(str(user_out))
    print(f"adapter saved -> {user_out}")

    # Merge: reload base then attach adapter and merge_and_unload.
    del trainer, model
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(user_out))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out))
    print(f"merged model -> {merged_out}")


if __name__ == "__main__":
    main()
