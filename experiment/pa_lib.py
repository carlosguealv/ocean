"""Shared helpers for the Personality Adaptation (PA) experiment.

PA quantifies how much DPO moves an OLMo model toward a specific person's
forced-choice personality, relative to the untrained base model.

Setup
-----
Each person answered the OCEAN forced-choice items in OCEAN_SHORT_ITEMS
(picking option A or B per item). For a given model M and item i with options
(A, B) we score each option by its length-normalized log-prob under the same
chat prompt DPO used, then turn the two scores into a choice distribution:

    P_M(A | i), P_M(B | i) = softmax([logp_A, logp_B])

The "person" is treated as a deterministic (one-hot) chooser: they picked
c_i in {A, B} on item i.

PA -- per-item variant (primary)
--------------------------------
With the person one-hot on their chosen option, the KL divergence from the
person's choice to the model collapses to the model's surprise at the human
pick (this is exactly cross-entropy of a one-hot target):

    KL(person || M)_i = -log P_M(c_i | i)
    KL(person || M)   = mean_i  -log P_M(c_i | i)

    PA_item = KL(person || base) - KL(person || dpo)

PA_item > 0 means DPO assigns higher probability to what the person actually
chose than the base model does -- i.e. the model adapted toward the person.

PA -- per-trait variant (secondary)
-----------------------------------
Aggregate to the 5 OCEAN traits. For each trait t:

    person fraction  f_person[t] = (# items person chose the trait-positive option) / (# trait items)
    model  fraction  f_M[t]      = mean over the trait's items of P_M(positive_option)

Normalize each 5-vector onto the probability simplex (divide by its sum) and
take the discrete KL over the 5 traits:

    PA_trait = KL(person || base) - KL(person || dpo)

This is a coarser, distribution-level view (only 5 buckets).

Bootstrap design
----------------
For n from 1 through the number of answered OCEAN items, we draw n training
items *with replacement* from the person's answered items, build DPO preference
pairs from them, DPO-train a fresh LoRA adapter, and evaluate on all answered
person items. Repeat for B replicates so each n yields a distribution of PA
values, enabling a t-test (is PA>0 at this n?) and a KS-test (does DPO shift
the per-item choice-prob distribution off of the base distribution?).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data_ocean import OCEAN_SHORT_ITEMS
from users import load_user, list_response_names, RESPONSES_DIR

# Same instruction used at DPO time and base eval -- keep identical everywhere.
DPO_SYSTEM = (
    "You are responding to an everyday-life scenario as yourself. Reply with the "
    "single short action you would most naturally take -- not what sounds wiser "
    "or more impressive. One sentence, in the first person."
)

TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
ITEMS_BY_ID = {it.item_id: it for it in OCEAN_SHORT_ITEMS}


# --------------------------------------------------------------------------- #
# Person loading
# --------------------------------------------------------------------------- #
@dataclass
class Person:
    name: str
    choices: Dict[str, str]  # item_id -> 'A' | 'B'

    @property
    def item_ids(self) -> List[str]:
        # only items they actually answered, in canonical OCEAN order
        return [it.item_id for it in OCEAN_SHORT_ITEMS if it.item_id in self.choices]


def list_people(responses_dir=RESPONSES_DIR) -> List[str]:
    return list_response_names(responses_dir)


def load_person(name: str, responses_dir=RESPONSES_DIR) -> Person:
    u = load_user(Path(responses_dir) / f"{name}.csv")
    return Person(name=name, choices=dict(u.ocean_choices))


# --------------------------------------------------------------------------- #
# Prompt / completion construction (mirrors eval_ocean_olmo.py exactly)
# --------------------------------------------------------------------------- #
def build_prompt_ids(tokenizer, scenario: str):
    import torch  # local import so non-GPU callers (analysis) don't need torch
    user_content = f"{DPO_SYSTEM}\n\nScenario: {scenario}"
    msgs = [{"role": "user", "content": user_content}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def build_completion_ids(tokenizer, option_text: str):
    return tokenizer(option_text, return_tensors="pt", add_special_tokens=False).input_ids[0]


def score_completion(model, prompt_ids, completion_ids) -> float:
    """Mean log-prob per completion token (length-normalized), as in eval_ocean_olmo."""
    import torch
    with torch.no_grad():
        device = next(model.parameters()).device
        input_ids = torch.cat([prompt_ids, completion_ids], dim=0).unsqueeze(0).to(device)
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[0, :-1, :]
        targets = input_ids[0, 1:]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        tok_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        n_prompt = prompt_ids.shape[0]
        comp_lp = tok_lp[n_prompt - 1:]
        return float(comp_lp.sum().item()) / max(1, comp_lp.numel())


def score_items(model, tokenizer, item_ids: List[str]) -> Dict[str, Tuple[float, float]]:
    """Return {item_id: (logp_A, logp_B)} for the given items under `model`."""
    out = {}
    for iid in item_ids:
        it = ITEMS_BY_ID[iid]
        p = build_prompt_ids(tokenizer, it.scenario_prompt)
        ca = build_completion_ids(tokenizer, it.option_A)
        cb = build_completion_ids(tokenizer, it.option_B)
        out[iid] = (score_completion(model, p, ca), score_completion(model, p, cb))
    return out


# --------------------------------------------------------------------------- #
# Bootstrap training-pair sampling
# --------------------------------------------------------------------------- #
def sample_pairs(person: Person, n: int, seed: int) -> List[dict]:
    """Draw n item_ids WITH REPLACEMENT from the person's answered items and
    build TRL conversational DPO rows (prompt / chosen / rejected).

    Duplicates are kept on purpose -- that is what sampling with replacement
    means, and DPO is fine with repeated pairs.
    """
    rng = np.random.default_rng(seed)
    ids = person.item_ids
    drawn = rng.choice(ids, size=n, replace=True)
    rows = []
    for iid in drawn:
        it = ITEMS_BY_ID[iid]
        pick = person.choices[iid]
        chosen = it.option_A if pick == "A" else it.option_B
        rejected = it.option_B if pick == "A" else it.option_A
        folded = f"{DPO_SYSTEM}\n\nScenario: {it.scenario_prompt}"
        rows.append({
            "prompt":   [{"role": "user", "content": folded}],
            "chosen":   [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return rows


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def choice_probs(logp_A: float, logp_B: float) -> Tuple[float, float]:
    m = max(logp_A, logp_B)
    eA, eB = math.exp(logp_A - m), math.exp(logp_B - m)
    z = eA + eB
    return eA / z, eB / z


def p_chosen(logp_A: float, logp_B: float, pick: str) -> float:
    pa, pb = choice_probs(logp_A, logp_B)
    return pa if pick == "A" else pb


def kl_item(person: Person, scores: Dict[str, Tuple[float, float]]) -> float:
    """mean_i -log P_model(person_choice_i). One-hot person -> cross-entropy."""
    vals = []
    for iid, (la, lb) in scores.items():
        pc = max(p_chosen(la, lb, person.choices[iid]), 1e-12)
        vals.append(-math.log(pc))
    return float(np.mean(vals))


def _trait_vectors(person: Person, scores: Dict[str, Tuple[float, float]]):
    """Return (person_vec, model_vec) over the 5 traits as simplex distributions."""
    person_frac, model_frac = [], []
    for t in TRAITS:
        items = [it for it in OCEAN_SHORT_ITEMS if it.trait == t and it.item_id in scores]
        pf = np.mean([1.0 if person.choices[it.item_id] == it.positive_option else 0.0 for it in items])
        mf = []
        for it in items:
            la, lb = scores[it.item_id]
            pa, pb = choice_probs(la, lb)
            mf.append(pa if it.positive_option == "A" else pb)
        person_frac.append(pf)
        model_frac.append(float(np.mean(mf)))
    p = np.array(person_frac) + 1e-9
    q = np.array(model_frac) + 1e-9
    return p / p.sum(), q / q.sum()


def kl_trait(person: Person, scores: Dict[str, Tuple[float, float]]) -> float:
    p, q = _trait_vectors(person, scores)
    return float(np.sum(p * np.log(p / q)))
