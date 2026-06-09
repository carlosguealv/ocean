"""Load the volunteer CSVs in responses/ and recover IPIP + OCEAN scores."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from data_ipip import IPIP_ITEMS, LABEL_TO_VALUE, score_ipip
from data_ocean import OCEAN_SHORT_ITEMS, score_ocean


RESPONSES_DIR = Path(__file__).resolve().parent.parent / "responses"


@dataclass
class UserData:
    name: str
    ipip_answers: Dict[int, int] = field(default_factory=dict)
    ocean_choices: Dict[str, str] = field(default_factory=dict)
    raw_ocean_answer_text: Dict[str, str] = field(default_factory=dict)

    @property
    def ipip_scores(self):
        return score_ipip(self.ipip_answers)

    @property
    def ocean_scores(self):
        return score_ocean(self.ocean_choices)


def _ocean_text_to_choice(item, text: str) -> str | None:
    if text.strip() == item.option_A.strip():
        return "A"
    if text.strip() == item.option_B.strip():
        return "B"
    return None


def load_user(path: Path) -> UserData:
    name = path.stem
    user = UserData(name=name)

    ipip_text_by_id = {it.id: it.text for it in IPIP_ITEMS}
    ocean_by_id = {it.item_id: it for it in OCEAN_SHORT_ITEMS}

    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            section = row["section"]
            item_id = row["item_id"]
            answer = row["answer"]
            if section == "ipip":
                num = int(item_id.split("_")[1])
                value = LABEL_TO_VALUE.get(answer)
                if value is not None:
                    user.ipip_answers[num] = value
            elif section == "ocean":
                item = ocean_by_id.get(item_id)
                if item is None:
                    continue
                choice = _ocean_text_to_choice(item, answer)
                if choice is not None:
                    user.ocean_choices[item_id] = choice
                    user.raw_ocean_answer_text[item_id] = answer

    return user


def list_response_names(responses_dir: Path = RESPONSES_DIR) -> List[str]:
    """Return response file stems from the live responses directory.

    Only files with at least one parseable OCEAN choice are included, because PA
    training needs preference pairs.
    """
    responses_dir = Path(responses_dir)
    if not responses_dir.exists():
        return []

    names = []
    for path in sorted(responses_dir.glob("*.csv")):
        user = load_user(path)
        if user.ocean_choices:
            names.append(path.stem)
    return names


def load_users(names: List[str]) -> List[UserData]:
    users = []
    for name in names:
        path = RESPONSES_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        users.append(load_user(path))
    return users
