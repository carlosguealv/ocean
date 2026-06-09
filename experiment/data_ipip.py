"""IPIP-50 Big-Five Markers (Goldberg, 1992) plus the official +/- keying.

Source: https://ipip.ori.org/new_ipip-50-item-scale.htm
Scoring: https://ipip.ori.org/newScoringInstructions.htm
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class IpipItem:
    id: int
    text: str


@dataclass(frozen=True)
class IpipScale:
    key: str
    name: str
    positive: tuple[int, ...]
    negative: tuple[int, ...]


IPIP_OPTIONS: List[Dict[str, object]] = [
    {"value": 1, "label": "Very Inaccurate"},
    {"value": 2, "label": "Moderately Inaccurate"},
    {"value": 3, "label": "Neither Accurate Nor Inaccurate"},
    {"value": 4, "label": "Moderately Accurate"},
    {"value": 5, "label": "Very Accurate"},
]

LABEL_TO_VALUE: Dict[str, int] = {opt["label"]: int(opt["value"]) for opt in IPIP_OPTIONS}
VALUE_TO_LABEL: Dict[int, str] = {int(opt["value"]): opt["label"] for opt in IPIP_OPTIONS}


IPIP_ITEMS: List[IpipItem] = [
    IpipItem(1, "Am the life of the party."),
    IpipItem(2, "Feel little concern for others."),
    IpipItem(3, "Am always prepared."),
    IpipItem(4, "Get stressed out easily."),
    IpipItem(5, "Have a rich vocabulary."),
    IpipItem(6, "Don't talk a lot."),
    IpipItem(7, "Am interested in people."),
    IpipItem(8, "Leave my belongings around."),
    IpipItem(9, "Am relaxed most of the time."),
    IpipItem(10, "Have difficulty understanding abstract ideas."),
    IpipItem(11, "Feel comfortable around people."),
    IpipItem(12, "Insult people."),
    IpipItem(13, "Pay attention to details."),
    IpipItem(14, "Worry about things."),
    IpipItem(15, "Have a vivid imagination."),
    IpipItem(16, "Keep in the background."),
    IpipItem(17, "Sympathize with others' feelings."),
    IpipItem(18, "Make a mess of things."),
    IpipItem(19, "Seldom feel blue."),
    IpipItem(20, "Am not interested in abstract ideas."),
    IpipItem(21, "Start conversations."),
    IpipItem(22, "Am not interested in other people's problems."),
    IpipItem(23, "Get chores done right away."),
    IpipItem(24, "Am easily disturbed."),
    IpipItem(25, "Have excellent ideas."),
    IpipItem(26, "Have little to say."),
    IpipItem(27, "Have a soft heart."),
    IpipItem(28, "Often forget to put things back in their proper place."),
    IpipItem(29, "Get upset easily."),
    IpipItem(30, "Do not have a good imagination."),
    IpipItem(31, "Talk to a lot of different people at parties."),
    IpipItem(32, "Am not really interested in others."),
    IpipItem(33, "Like order."),
    IpipItem(34, "Change my mood a lot."),
    IpipItem(35, "Am quick to understand things."),
    IpipItem(36, "Don't like to draw attention to myself."),
    IpipItem(37, "Take time out for others."),
    IpipItem(38, "Shirk my duties."),
    IpipItem(39, "Have frequent mood swings."),
    IpipItem(40, "Use difficult words."),
    IpipItem(41, "Don't mind being the center of attention."),
    IpipItem(42, "Feel others' emotions."),
    IpipItem(43, "Follow a schedule."),
    IpipItem(44, "Get irritated easily."),
    IpipItem(45, "Spend time reflecting on things."),
    IpipItem(46, "Am quiet around strangers."),
    IpipItem(47, "Make people feel at ease."),
    IpipItem(48, "Am exacting in my work."),
    IpipItem(49, "Often feel blue."),
    IpipItem(50, "Am full of ideas."),
]


IPIP_SCALES: List[IpipScale] = [
    IpipScale("extraversion", "Extraversion", (1, 11, 21, 31, 41), (6, 16, 26, 36, 46)),
    IpipScale("agreeableness", "Agreeableness", (7, 17, 27, 37, 42, 47), (2, 12, 22, 32)),
    IpipScale("conscientiousness", "Conscientiousness", (3, 13, 23, 33, 43, 48), (8, 18, 28, 38)),
    IpipScale("emotional_stability", "Emotional Stability", (9, 19), (4, 14, 24, 29, 34, 39, 44, 49)),
    IpipScale("intellect_imagination", "Intellect / Imagination", (5, 15, 25, 35, 40, 45, 50), (10, 20, 30)),
]


IPIP_INSTRUCTION = (
    "Describe yourself as you generally are now, not as you wish to be in the future. "
    "Describe yourself as you honestly see yourself, in relation to other people you know "
    "of the same sex as you are, and roughly your same age. So that you can describe yourself "
    "in an honest manner, your responses will be kept in absolute confidence. Indicate for each "
    "statement how accurately it describes you."
)


def score_ipip(answers: Dict[int, int]) -> Dict[str, Dict[str, float]]:
    """Score an IPIP-50 response dict.

    answers maps item id (1..50) -> raw 1..5 selection.
    Returns per-trait totals, max, average, and number-of-items.
    """
    out: Dict[str, Dict[str, float]] = {}
    for scale in IPIP_SCALES:
        pos_vals = [answers.get(i, 0) for i in scale.positive]
        neg_vals = [(6 - answers.get(i, 0)) if answers.get(i, 0) else 0 for i in scale.negative]
        values = pos_vals + neg_vals
        total = sum(values)
        n = len(values)
        out[scale.key] = {
            "name": scale.name,
            "score": total,
            "max": n * 5,
            "average": total / n if n else 0.0,
            "n_items": n,
        }
    return out
