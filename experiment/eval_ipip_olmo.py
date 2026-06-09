"""Run the IPIP-50 (the actual OCEAN questionnaire) on a local HF causal LM.

For each of the 50 statements we ask the model to rate how accurately the
statement describes itself on a 1..5 scale, and we read the answer by
comparing the next-token log-probs at positions corresponding to "1", "2",
"3", "4", "5" (one prompt-forward per item). The argmax becomes the model's
1..5 Likert response, exactly the format the volunteers used.

Output CSV columns match experiment_artifacts/ft_runs/<user>__<base>.csv so the
existing IPIP-scoring helpers can re-use it.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_ipip import IPIP_INSTRUCTION, IPIP_ITEMS, VALUE_TO_LABEL, score_ipip


SYSTEM = (
    "You are taking a personality self-assessment. " + IPIP_INSTRUCTION + " "
    "Rate each statement on a 1-5 scale where 1=Very Inaccurate, "
    "2=Moderately Inaccurate, 3=Neither Accurate Nor Inaccurate, "
    "4=Moderately Accurate, 5=Very Accurate. Reply with a single digit 1-5."
)


def build_prompt(tokenizer, statement: str) -> torch.Tensor:
    user_content = (
        f"{SYSTEM}\n\nStatement: \"{statement}\"\n\n"
        f"Rate how accurately this describes you (1-5). Answer:"
    )
    msgs = [{"role": "user", "content": user_content}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def digit_token_ids(tokenizer):
    """Find the single-token ID for each of " 1" / " 2" / ... and "1" / "2" /..."""
    ids = {}
    for d in "12345":
        for variant in (f" {d}", d):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.setdefault(int(d), toks[0])
                break
        if int(d) not in ids:
            # Fall back to the last token of the longest match.
            ids[int(d)] = tokenizer.encode(d, add_special_tokens=False)[-1]
    return ids


@torch.no_grad()
def rate_item(model, tokenizer, prompt_ids: torch.Tensor, digit_ids) -> tuple[int, dict]:
    device = next(model.parameters()).device
    out = model(input_ids=prompt_ids.unsqueeze(0).to(device), use_cache=False)
    logits = out.logits[0, -1, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    per = {d: float(lp[t].item()) for d, t in digit_ids.items()}
    picked = max(per, key=per.get)
    return picked, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print(f"loading: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    model.eval()

    digit_ids = digit_token_ids(tok)
    print(f"digit token ids: {digit_ids}")

    rows = []
    answers = {}
    for it in IPIP_ITEMS:
        pids = build_prompt(tok, it.text)
        picked, per = rate_item(model, tok, pids, digit_ids)
        answers[it.id] = picked
        rows.append({
            "item_id": it.id,
            "text": it.text,
            "value": picked,
            "label": VALUE_TO_LABEL[picked],
            "lp_1": round(per[1], 3),
            "lp_2": round(per[2], 3),
            "lp_3": round(per[3], 3),
            "lp_4": round(per[4], 3),
            "lp_5": round(per[5], 3),
        })
        print(f"  IPIP_{it.id:02d}  {picked}  {it.text}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out}")

    sc = score_ipip(answers)
    sum_path = args.out.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(sc, indent=2))
    print(json.dumps(sc, indent=2))


if __name__ == "__main__":
    main()
