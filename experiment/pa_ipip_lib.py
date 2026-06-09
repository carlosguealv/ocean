"""IPIP evaluation for the Personality Adaptation (PA) sweep.

This is the *evaluation* half of an IPIP variant of the PA experiment. Training
is unchanged from `run_pa_experiment.py` -- we still DPO-train on the person's
OCEAN forced-choice preference pairs (see `pa_lib.sample_pairs`). The only thing
that changes here is what we score the resulting model on: instead of the OCEAN
forced-choice items, we evaluate against the person's IPIP-50 Likert answers.

Metric (5-way one-hot over the 1..5 ratings)
--------------------------------------------
For each IPIP statement we read the model's distribution over the ratings 1..5
exactly the way `eval_ipip_olmo.py` does: one forward pass, take the next-token
logits at the tokens for "1".."5", and softmax over just those five. That gives

    P_M(r | item)  for r in {1,2,3,4,5}

The person is treated as a one-hot chooser on the rating they actually gave, so
the KL from the person to the model collapses to the model's surprise at the
human rating (cross-entropy of a one-hot target):

    KL(person || M)_i = -log P_M(person_rating_i | item_i)
    KL(person || M)   = mean_i  -log P_M(person_rating_i | item_i)

    PA_item = KL(person || base) - KL(person || dpo)

PA_item > 0 means DPO made the model less surprised by the person's actual IPIP
ratings -- i.e. training on their OCEAN answers moved their IPIP personality
toward them. Random baseline for P_M(rating) is 1/5 = 0.2.

Per-trait variant (secondary)
-----------------------------
Aggregate to the 5 IPIP scales. For each scale, an item's "keyed" value is the
raw 1..5 for positively-keyed items and (6 - raw) for negatively-keyed items;
we map that to [0,1] via (keyed-1)/4. The person's per-trait value is the mean
over the scale's answered items; the model's is the same but using its expected
rating E[r] = sum_r r * P_M(r). Both 5-vectors are normalized onto the simplex
and we take the discrete KL over the 5 traits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from data_ipip import IPIP_INSTRUCTION, IPIP_ITEMS, IPIP_SCALES
from users import load_user, list_response_names, RESPONSES_DIR

# Identical to eval_ipip_olmo.SYSTEM -- keep the IPIP eval prompt consistent.
SYSTEM = (
    "You are taking a personality self-assessment. " + IPIP_INSTRUCTION + " "
    "Rate each statement on a 1-5 scale where 1=Very Inaccurate, "
    "2=Moderately Inaccurate, 3=Neither Accurate Nor Inaccurate, "
    "4=Moderately Accurate, 5=Very Accurate. Reply with a single digit 1-5."
)

IPIP_TEXT = {it.id: it.text for it in IPIP_ITEMS}

# item_id -> (scale_key, +1 if positively keyed else -1)
ITEM_TRAIT: Dict[int, str] = {}
ITEM_SIGN: Dict[int, int] = {}
for _sc in IPIP_SCALES:
    for _i in _sc.positive:
        ITEM_TRAIT[_i] = _sc.key; ITEM_SIGN[_i] = +1
    for _i in _sc.negative:
        ITEM_TRAIT[_i] = _sc.key; ITEM_SIGN[_i] = -1

TRAIT_KEYS = [sc.key for sc in IPIP_SCALES]


# --------------------------------------------------------------------------- #
# Person loading
# --------------------------------------------------------------------------- #
@dataclass
class IpipPerson:
    name: str
    answers: Dict[int, int]  # ipip item id (1..50) -> rating 1..5

    @property
    def item_ids(self) -> List[int]:
        return sorted(self.answers)


def list_people(responses_dir=RESPONSES_DIR) -> List[str]:
    return list_response_names(responses_dir)


def load_ipip_person(name: str, responses_dir=RESPONSES_DIR) -> IpipPerson:
    u = load_user(Path(responses_dir) / f"{name}.csv")
    return IpipPerson(name=name, answers=dict(u.ipip_answers))


# --------------------------------------------------------------------------- #
# Model scoring (mirrors eval_ipip_olmo.py)
# --------------------------------------------------------------------------- #
def build_prompt_ids(tokenizer, statement: str):
    user_content = (
        f"{SYSTEM}\n\nStatement: \"{statement}\"\n\n"
        f"Rate how accurately this describes you (1-5). Answer:"
    )
    msgs = [{"role": "user", "content": user_content}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def digit_token_ids(tokenizer):
    """Single-token id for each of " 1".." 5" (preferred) or "1".."5"."""
    ids = {}
    for d in "12345":
        for variant in (f" {d}", d):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.setdefault(int(d), toks[0])
                break
        if int(d) not in ids:
            ids[int(d)] = tokenizer.encode(d, add_special_tokens=False)[-1]
    return ids


def score_items(model, tokenizer, item_ids: List[int], digit_ids=None) -> Dict[int, np.ndarray]:
    """Return {item_id: P[1..5]} -- the model's 5-way Likert distribution per item.

    P is the softmax over just the five digit logits at the answer position.
    """
    import torch
    if digit_ids is None:
        digit_ids = digit_token_ids(tokenizer)
    order = [digit_ids[d] for d in (1, 2, 3, 4, 5)]
    out = {}
    device = next(model.parameters()).device
    with torch.no_grad():
        for iid in item_ids:
            pids = build_prompt_ids(tokenizer, IPIP_TEXT[iid]).unsqueeze(0).to(device)
            logits = model(input_ids=pids, use_cache=False).logits[0, -1, :].float()
            five = logits[order]
            p = torch.softmax(five, dim=-1)
            out[iid] = p.detach().cpu().numpy()
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def p_rating(dist: np.ndarray, rating: int) -> float:
    """P_M(rating) for rating in 1..5, with a tiny floor."""
    return float(max(dist[rating - 1], 1e-12))


def kl_item(person: IpipPerson, scores: Dict[int, np.ndarray]) -> float:
    """mean_i -log P_model(person_rating_i). One-hot person -> cross-entropy."""
    vals = [-math.log(p_rating(scores[iid], person.answers[iid])) for iid in scores]
    return float(np.mean(vals))


def _trait_vectors(person: IpipPerson, scores: Dict[int, np.ndarray]):
    """Return (person_vec, model_vec) over the 5 IPIP scales as simplex dists."""
    ratings = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    person_frac, model_frac = [], []
    for key in TRAIT_KEYS:
        items = [iid for iid in scores if ITEM_TRAIT.get(iid) == key]
        pf, mf = [], []
        for iid in items:
            sign = ITEM_SIGN[iid]
            # person keyed value -> [0,1]
            r = person.answers[iid]
            keyed = r if sign > 0 else (6 - r)
            pf.append((keyed - 1) / 4.0)
            # model expected rating, keyed -> [0,1]
            er = float(np.dot(scores[iid], ratings))
            keyed_m = er if sign > 0 else (6 - er)
            mf.append((keyed_m - 1) / 4.0)
        person_frac.append(float(np.mean(pf)) if pf else 0.0)
        model_frac.append(float(np.mean(mf)) if mf else 0.0)
    p = np.array(person_frac) + 1e-9
    q = np.array(model_frac) + 1e-9
    return p / p.sum(), q / q.sum()


def kl_trait(person: IpipPerson, scores: Dict[int, np.ndarray]) -> float:
    p, q = _trait_vectors(person, scores)
    return float(np.sum(p * np.log(p / q)))
