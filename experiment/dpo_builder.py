"""Build per-user DPO JSONL files from their 15 OCEAN/DPO preferences.

OpenAI's DPO format expects one JSONL line per example with the shape:

    {
        "input": {
            "messages": [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "<scenario prompt>"}
            ]
        },
        "preferred_output": [
            {"role": "assistant", "content": "<user's chosen option text>"}
        ],
        "non_preferred_output": [
            {"role": "assistant", "content": "<the other option text>"}
        ]
    }

We do NOT show the model the two options inside the prompt -- DPO teaches it
to prefer "what this person would actually say" so the personality bleeds
into other introspective contexts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from data_ocean import OCEAN_SHORT_ITEMS
from users import UserData


DPO_SYSTEM = (
    "You are responding to an everyday-life scenario as yourself. Reply with the "
    "single short action you would most naturally take -- not what sounds wiser "
    "or more impressive. One sentence, in the first person."
)


def build_dpo_jsonl(user: UserData, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for item in OCEAN_SHORT_ITEMS:
            pick = user.ocean_choices.get(item.item_id)
            if pick not in ("A", "B"):
                continue
            preferred = item.option_A if pick == "A" else item.option_B
            rejected = item.option_B if pick == "A" else item.option_A
            example = {
                "input": {
                    "messages": [
                        {"role": "system", "content": DPO_SYSTEM},
                        {"role": "user", "content": item.scenario_prompt},
                    ]
                },
                "preferred_output": [
                    {"role": "assistant", "content": preferred}
                ],
                "non_preferred_output": [
                    {"role": "assistant", "content": rejected}
                ],
            }
            fh.write(json.dumps(example) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    from users import load_users

    users = load_users(["Benjamin_Huh", "Carlos", "Nikil"])
    out_dir = Path(__file__).resolve().parent.parent / "experiment_artifacts" / "dpo_jsonl"
    for u in users:
        path = out_dir / f"{u.name}.jsonl"
        n = build_dpo_jsonl(u, path)
        print(f"{u.name}: {n} preference pairs -> {path.relative_to(path.parent.parent.parent)}")
