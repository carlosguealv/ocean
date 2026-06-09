"""Shared OpenAI client loader."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")


def get_client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set; create .env at project root.")
    return OpenAI(api_key=key)
