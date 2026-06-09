"""Scale the forced-choice DPO section from 50 -> 100 items.

Appends 50 new items (10 per trait, ids x11..x20) to ocean_dpo_items.csv, then
regenerates the app data (src/data/ocean.js) and the experiment loader
(experiment/data_ocean.py) from the 100-item CSV so all three stay in sync.

The IPIP-50 "OCEAN test" is untouched -- only the A/B DPO section grows.

`pos` = which option ('A'/'B') is the trait-positive choice. For Neuroticism,
trait-positive = high neuroticism (more anxious/ruminative), matching the
existing convention.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "ocean_dpo_items.csv"
OCEAN_JS = ROOT / "src" / "data" / "ocean.js"
DATA_OCEAN = ROOT / "experiment" / "data_ocean.py"

# (trait, scenario, option_A, option_B, pos)  -- 10 new per trait
NEW = {
 "Openness": [
  ("A weekend class on a subject you know nothing about is open for signups.",
   "Sign up and see what it's like.", "Stick to plans you already have.", "A"),
  ("A friend shares abstract art that 'doesn't look like anything'.",
   "Decide it's not for you.", "Sit with it and form your own read.", "B"),
  ("The menu lists a dish with ingredients you can't quite picture.",
   "Order it to find out.", "Choose a dish you already know you like.", "A"),
  ("A late-night conversation drifts toward big 'what if' questions.",
   "Steer it back to practical topics.", "Follow the tangents wherever they go.", "B"),
  ("Your commute could go through an unfamiliar part of town.",
   "Take the new way and look around.", "Keep the route you know.", "A"),
  ("Someone offers to swap your usual music for a genre you never play.",
   "Give the new genre a real listen.", "Put your usual playlist back on.", "A"),
  ("A community board advertises a workshop in a craft you've never tried.",
   "Sign up out of curiosity.", "Pass; it's not your area.", "A"),
  ("A book everyone calls 'strange and hard to follow' sits on the shelf.",
   "Reach for something easier.", "Start it and see where it leads.", "B"),
  ("On a trip, the guide offers an off-itinerary detour somewhere odd.",
   "Take the detour.", "Stick to the planned stops.", "A"),
  ("A coworker explains an idea with a metaphor that bends your brain.",
   "Ask them to keep unpacking it.", "Ask for the plain version instead.", "A"),
 ],
 "Conscientiousness": [
  ("A new project kicks off Monday.",
   "Sketch a plan and milestones first.", "Jump in and sort the structure later.", "A"),
  ("Your desk has gotten cluttered over the week.",
   "Leave it; you know where things are.", "Take ten minutes to tidy it now.", "B"),
  ("A deadline is two weeks out.",
   "Start chipping away today.", "Wait until it's closer to feel the push.", "A"),
  ("You're packing for an early flight.",
   "Lay everything out the night before.", "Trust you'll grab it in the morning.", "A"),
  ("A form needs filling with careful details.",
   "Skim and fill in the gist quickly.", "Work through every field precisely.", "B"),
  ("Your savings could use a closer look.",
   "Set a budget and track it.", "Keep a rough sense and move on.", "A"),
  ("A friend asks you to confirm plans for next month.",
   "Put it in the calendar right away.", "Keep it loosely in mind for now.", "A"),
  ("Halfway through a task you spot a small error.",
   "Fix it now before moving on.", "Note it and keep going.", "A"),
  ("Instructions came with the new gadget.",
   "Read them through before starting.", "Start using it and check if you get stuck.", "A"),
  ("It's the end of the workday.",
   "Leave the loose ends for tomorrow.", "Wrap up and set up tomorrow's start.", "B"),
 ],
 "Extraversion": [
  ("A party invite arrives for Friday.",
   "RSVP yes, sounds fun.", "Lean toward a quiet night instead.", "A"),
  ("In a workshop, the floor opens for volunteers.",
   "Raise your hand to go first.", "Wait and let others step up.", "A"),
  ("You're seated next to a stranger on a long train ride.",
   "Strike up a conversation.", "Keep to yourself with headphones.", "A"),
  ("A weekend is wide open.",
   "Fill it with people and plans.", "Keep it low-key and mostly solo.", "A"),
  ("At lunch the group is loud and lively.",
   "Find a calmer corner.", "Jump into the liveliest table.", "B"),
  ("A new coworker just joined the team.",
   "Go introduce yourself right away.", "Let an introduction happen naturally.", "A"),
  ("You have a bit of personal news to share.",
   "Call a few people to tell them.", "Mention it when it happens to come up.", "A"),
  ("The meeting is winding down.",
   "Linger to chat with people.", "Head out to recharge on your own.", "A"),
  ("A karaoke mic is making its way around.",
   "Pass it along, not for you.", "Take a turn and enjoy it.", "B"),
  ("You walk into a room of mostly strangers.",
   "Work the room and meet people.", "Stay near the one person you know.", "A"),
 ],
 "Agreeableness": [
  ("A friend cancels on you at the last minute again.",
   "Let them know it's becoming a pattern.", "Give them the benefit of the doubt.", "B"),
  ("You and someone reach for the last open parking spot.",
   "Wave them ahead and find another.", "Take it; you saw it first.", "A"),
  ("A teammate's idea is a bit weaker than yours.",
   "Make the case for your own.", "Find what's good in theirs and build on it.", "B"),
  ("Someone cuts in line ahead of you.",
   "Let it go; not worth it.", "Speak up about the order.", "A"),
  ("A relative asks for a favor that's inconvenient.",
   "Find a way to help anyway.", "Be honest that you can't this time.", "A"),
  ("A stranger asks for directions while you're busy.",
   "Point vaguely and keep moving.", "Stop and help them out.", "B"),
  ("A debate with a friend is heating up.",
   "Soften it and look for common ground.", "Hold your line and press the point.", "A"),
  ("A coworker takes credit for work you shared.",
   "Let the team sort it out kindly.", "Set the record straight directly.", "A"),
  ("A new policy at work seems unfair to you.",
   "Question it openly.", "Trust there's a good reason for now.", "B"),
  ("Someone gives you unusually blunt feedback.",
   "Assume they mean well and thank them.", "Push back on how it was said.", "A"),
 ],
 "Neuroticism": [
  ("A text from your boss says 'let's talk tomorrow'.",
   "Turn over what it might be all evening.", "Assume it's routine and relax.", "A"),
  ("You just hit send on an important email.",
   "Move on to the next thing.", "Reread your sent copy for mistakes.", "B"),
  ("Plans change suddenly at the last minute.",
   "Roll with it pretty easily.", "Feel thrown and need a moment.", "B"),
  ("A small mistake slips into your work.",
   "Let it go once it's fixed.", "Keep replaying it in your head.", "B"),
  ("You're waiting on some important news.",
   "Distract yourself and stay calm.", "Check your phone every few minutes.", "B"),
  ("A friend seems a little short with you today.",
   "Assume they're just busy.", "Worry that you did something wrong.", "B"),
  ("Turbulence shakes the plane.",
   "Grip the seat and brace for worse.", "Figure it's normal and read on.", "A"),
  ("You realize you forgot to lock the door.",
   "Trust it's probably fine.", "Feel uneasy until you can check.", "B"),
  ("A big change is coming at work.",
   "Feel anxious about the unknown.", "Feel curious and steady about it.", "A"),
  ("Someone leaves you on read for hours.",
   "Don't think much of it.", "Start guessing what it means.", "B"),
 ],
}

TRAIT_PREFIX = {"Openness": "O", "Conscientiousness": "C", "Extraversion": "E",
                "Agreeableness": "A", "Neuroticism": "N"}


def main():
    # how many of each trait already exist -> continue numbering
    existing = list(csv.DictReader(CSV.open(newline="", encoding="utf-8")))
    counts = {}
    for r in existing:
        counts[r["trait"]] = counts.get(r["trait"], 0) + 1

    new_rows = []
    for trait, items in NEW.items():
        start = counts.get(trait, 0)
        pfx = TRAIT_PREFIX[trait]
        for i, (scn, a, b, pos) in enumerate(items):
            iid = f"{pfx}{start + i + 1:02d}"
            a_dir = "high_trait" if pos == "A" else "low_trait"
            b_dir = "low_trait" if pos == "A" else "high_trait"
            high = "more" if trait != "Neuroticism" else "more anxious/reactive,"
            rationale = (f"The trait-positive option is the {'first' if pos=='A' else 'second'} one; "
                         f"it reflects higher {trait}.")
            new_rows.append([iid, trait, scn, a, b, a_dir, b_dir, rationale])

    # append, preserving the original 50 rows verbatim
    def q(s: str) -> str:
        return '"' + s.replace('"', '""') + '"'
    with CSV.open("a", newline="", encoding="utf-8") as fh:
        for iid, trait, scn, a, b, ad, bd, rat in new_rows:
            fh.write(",".join([iid, trait, q(scn), q(a), q(b), ad, bd, q(rat)]) + "\n")
    print(f"appended {len(new_rows)} rows -> {CSV.name}")

    # reload all 100 and regenerate downstream
    allrows = list(csv.DictReader(CSV.open(newline="", encoding="utf-8")))
    print(f"total items now: {len(allrows)}")
    gen_ocean_js(allrows)
    gen_data_ocean(allrows)


def gen_ocean_js(rows):
    def js(s):  # JSON string literal is valid JS
        return json.dumps(s, ensure_ascii=False)
    out = [
        "// 100 OCEAN forced-choice DPO items (mirrors ocean_dpo_items.csv in the project root).",
        "// AUTO-GENERATED by experiment/scale_to_100.py -- edit the CSV and regenerate.",
        "// Each item presents a realistic everyday situation with two equally respectable",
        "// responses. The volunteer picks the one that feels more like what they would do.",
        "",
        "export const OCEAN_INSTRUCTION =",
        "  'For each scenario, pick the response that feels more like what you would naturally do — not the one that sounds wiser or more impressive. Both options are reasonable.';",
        "",
        "export const OCEAN_ITEMS = [",
    ]
    for r in rows:
        out += [
            "  {",
            f"    item_id: {js(r['item_id'])},",
            f"    trait: {js(r['trait'])},",
            f"    scenario_prompt:",
            f"      {js(r['scenario_prompt'])},",
            f"    option_A: {js(r['option_A'])},",
            f"    option_B: {js(r['option_B'])},",
            "  },",
        ]
    out += [
        "];",
        "",
        "// The DPO section now asks every item (all 100).",
        "export const OCEAN_SHORT_ITEMS = OCEAN_ITEMS;",
        "",
    ]
    OCEAN_JS.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {OCEAN_JS.relative_to(ROOT)} ({len(rows)} items)")


def gen_data_ocean(rows):
    header = '''"""OCEAN forced-choice DPO items (all 100), loaded from ocean_dpo_items.csv.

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
'''
    score = '''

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
'''
    DATA_OCEAN.write_text(header + score, encoding="utf-8")
    print(f"wrote {DATA_OCEAN.relative_to(ROOT)} (loads from CSV)")


if __name__ == "__main__":
    main()
