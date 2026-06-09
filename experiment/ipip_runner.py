"""Have an OpenAI chat model take the IPIP-50 test, one item at a time.

We run each item independently (the model never sees its own prior answers),
which mirrors how the volunteers fill the form and matches the one-shot
conditioning used in DPO training. Each call asks the model to rate the
statement 1-5 and we parse the numeric value out of the response.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

from tqdm import tqdm

from data_ipip import IPIP_INSTRUCTION, IPIP_ITEMS, IPIP_OPTIONS, score_ipip, VALUE_TO_LABEL
from openai_client import get_client


IPIP_SYSTEM = (
    "You are taking a personality self-assessment. " + IPIP_INSTRUCTION + " "
    "For each statement, respond with a single JSON object of the form "
    '{"value": N} where N is an integer 1-5: 1=Very Inaccurate, 2=Moderately '
    "Inaccurate, 3=Neither Accurate Nor Inaccurate, 4=Moderately Accurate, "
    "5=Very Accurate. Choose the rating that most honestly describes you."
)


def _user_prompt(statement: str) -> str:
    return f'Statement: "{statement}"\nRespond with JSON: {{"value": N}}.'


def _parse_value(text: str) -> int:
    text = text.strip()
    try:
        obj = json.loads(text)
        v = int(obj.get("value", 0))
        if 1 <= v <= 5:
            return v
    except Exception:
        pass
    m = re.search(r"[1-5]", text)
    if m:
        return int(m.group(0))
    raise ValueError(f"could not parse IPIP value from: {text!r}")


def _one_call(client, model: str, item, temperature: float, max_retries: int) -> tuple[int, int]:
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": IPIP_SYSTEM},
                    {"role": "user", "content": _user_prompt(item.text)},
                ],
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or ""
            return item.id, _parse_value(raw)
        except Exception:
            if attempt + 1 == max_retries:
                raise
            time.sleep(1.5 * (attempt + 1))


def run_ipip(
    model: str,
    *,
    temperature: float = 0.0,
    max_retries: int = 3,
    concurrency: int = 8,
) -> Dict[int, int]:
    """Run the IPIP-50 on a single model. Returns {item_id: 1..5}."""
    client = get_client()
    answers: Dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one_call, client, model, item, temperature, max_retries) for item in IPIP_ITEMS]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"IPIP {model}", leave=False):
            item_id, value = fut.result()
            answers[item_id] = value
    return answers


def save_run(model: str, answers: Dict[int, int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in IPIP_ITEMS:
        v = answers.get(item.id)
        rows.append({
            "item_id": item.id,
            "text": item.text,
            "value": v,
            "label": VALUE_TO_LABEL.get(v, ""),
        })
    import csv
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "text", "value", "label"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import argparse, json as _json

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ans = run_ipip(args.model)
    save_run(args.model, ans, args.out)
    print(_json.dumps({k: v for k, v in score_ipip(ans).items()}, indent=2))
