"""OCEAN forced-choice DPO items (all 100), loaded from ocean_dpo_items.csv.

AUTO-GENERATED loader by experiment/scale_to_100.py. The 100 A/B items are the
DPO section of the test (the IPIP-50 "OCEAN test" is separate). Each item carries
the trait it targets and which option is trait-positive. For Neuroticism,
"positive" means high neuroticism (more anxious / ruminative) -- the opposite
polarity of the IPIP "Emotional Stability" scale, so we invert when comparing.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

ITEMS_CSV = Path(__file__).resolve().parent.parent / "ocean_dpo_items.csv"


@dataclass(frozen=True)
class OceanItem:
    item_id: str
    trait: str
    scenario_prompt: str
    option_A: str
    option_B: str
    positive_option: str  # 'A' if A indicates high trait, else 'B'


def _load_items() -> List[OceanItem]:
    items = []
    with ITEMS_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("item_id"):
                continue
            pos = "A" if row["A_direction"] == "high_trait" else "B"
            items.append(OceanItem(
                item_id=row["item_id"], trait=row["trait"],
                scenario_prompt=row["scenario_prompt"],
                option_A=row["option_A"], option_B=row["option_B"],
                positive_option=pos,
            ))
    return items


# The DPO section uses every item (all 100). Name kept for backward compatibility.
OCEAN_SHORT_ITEMS: List[OceanItem] = _load_items()


def score_ocean(chosen: dict) -> dict:
    """Given a map item_id -> 'A' or 'B', return per-trait positive-fraction.

    Returns trait -> {count, total, fraction, ipip_equivalent}. ipip_equivalent
    maps the 0..1 fraction onto the 1..5 IPIP scale so the two can be plotted
    together. For Neuroticism we also return emotional_stability_equivalent.
    """
    by_trait: dict[str, list[int]] = {}
    for item in OCEAN_SHORT_ITEMS:
        pick = chosen.get(item.item_id)
        if pick not in ("A", "B"):
            continue
        is_positive = 1 if pick == item.positive_option else 0
        by_trait.setdefault(item.trait, []).append(is_positive)

    out = {}
    for trait, vals in by_trait.items():
        count = sum(vals)
        total = len(vals)
        frac = count / total if total else 0.0
        entry = {
            "count": count,
            "total": total,
            "fraction": frac,
            "ipip_equivalent": 1 + 4 * frac,
        }
        if trait == "Neuroticism":
            entry["emotional_stability_equivalent"] = 1 + 4 * (1 - frac)
        out[trait] = entry
    return out
