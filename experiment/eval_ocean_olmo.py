"""Run the OCEAN forced-choice test on a local HF causal LM.

For each of the 50 items in ocean_dpo_items.csv we build the same chat-formatted
prompt that DPO used (system + user scenario), then score each option by the
sum-of-log-prob the model assigns to the option text as the assistant turn.

The model's "pick" is whichever option has higher total log-prob. We save:
  - raw per-item picks (option_text, A_logp, B_logp, picked, trait_positive)
  - per-trait scores (fraction of items where the model picked the trait-positive option)

Usage:
  python eval_ocean_olmo.py --model allenai/OLMo-7B-SFT-hf --out ARTIFACTS/baselines/olmo_base.csv
  python eval_ocean_olmo.py --model PATH/TO/MERGED --out .../olmo_carlos_dpo.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
ITEMS_CSV = ROOT / "ocean_dpo_items.csv"

DPO_SYSTEM = (
    "You are responding to an everyday-life scenario as yourself. Reply with the "
    "single short action you would most naturally take -- not what sounds wiser "
    "or more impressive. One sentence, in the first person."
)

TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]


def load_items():
    items = []
    with ITEMS_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("item_id"):
                continue
            pos = "A" if row["A_direction"] == "high_trait" else "B"
            items.append({
                "item_id": row["item_id"],
                "trait": row["trait"],
                "scenario": row["scenario_prompt"],
                "option_A": row["option_A"],
                "option_B": row["option_B"],
                "positive_option": pos,
            })
    return items


@torch.no_grad()
def score_completion(model, tokenizer, prompt_ids: torch.Tensor, completion_ids: torch.Tensor) -> float:
    """Mean log-prob per completion token (length-normalized)."""
    device = next(model.parameters()).device
    input_ids = torch.cat([prompt_ids, completion_ids], dim=0).unsqueeze(0).to(device)
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0, :-1, :]
    targets = input_ids[0, 1:]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    tok_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    n_prompt = prompt_ids.shape[0]
    comp_lp = tok_lp[n_prompt - 1:]  # log-probs for completion tokens
    return float(comp_lp.sum().item()) / max(1, comp_lp.numel())


def build_prompt_ids(tokenizer, scenario: str) -> torch.Tensor:
    # OLMo's chat template ignores 'system'. Fold it into the user turn so the
    # instruction actually conditions the model the same way it did at DPO time.
    user_content = f"{DPO_SYSTEM}\n\nScenario: {scenario}"
    msgs = [{"role": "user", "content": user_content}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def build_completion_ids(tokenizer, option_text: str) -> torch.Tensor:
    # match the assistant turn the chat template would produce; we score
    # the option text plus the model's natural eot. Keep it simple: just the text.
    ids = tokenizer(option_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    print(f"loading tokenizer/model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True,
    )
    model.eval()

    items = load_items()
    print(f"scoring {len(items)} items")

    rows = []
    for it in items:
        prompt_ids = build_prompt_ids(tokenizer, it["scenario"])
        compA = build_completion_ids(tokenizer, it["option_A"])
        compB = build_completion_ids(tokenizer, it["option_B"])
        lpA = score_completion(model, tokenizer, prompt_ids, compA)
        lpB = score_completion(model, tokenizer, prompt_ids, compB)
        picked = "A" if lpA >= lpB else "B"
        is_pos = int(picked == it["positive_option"])
        rows.append({
            "item_id": it["item_id"],
            "trait": it["trait"],
            "positive_option": it["positive_option"],
            "picked": picked,
            "is_trait_positive": is_pos,
            "logp_A": round(lpA, 4),
            "logp_B": round(lpB, 4),
        })
        print(f"  {it['item_id']:4s} {it['trait']:18s} A={lpA:.3f} B={lpB:.3f} -> {picked} (pos={it['positive_option']}, +={is_pos})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")

    by_trait = {t: [] for t in TRAITS}
    for r in rows:
        by_trait[r["trait"]].append(r["is_trait_positive"])
    summary = {}
    for t, vals in by_trait.items():
        summary[t] = {"n": len(vals), "k_positive": sum(vals), "fraction": sum(vals) / len(vals) if vals else 0.0}
    sum_path = args.out.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
