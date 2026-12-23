"""Robust JSON extraction and parsing utilities for untrusted LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, stripping optional markdown fences.

    Raises:
        ValueError: If no valid JSON object can be extracted.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM returned empty or non-string response.")

    text = raw_text.strip()

    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence extraction
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # 3. First balanced {...} block extraction
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON object in LLM response: {exc}") from exc

    raise ValueError("No valid JSON object found in LLM response.")
