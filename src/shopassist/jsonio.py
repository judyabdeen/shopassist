"""Asking the model for a JSON object and surviving the ways it can go wrong (code fences, prose around it, cut-off text)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
REPAIR_NOTE = "\n\nYour previous reply could not be read as JSON. Reply again with ONE JSON object and nothing else: no explanation, no code fence."


class AgentError(Exception):
    """The agent cannot continue (for example the model keeps answering without valid JSON)."""


def extract_json(text: str) -> dict | None:
    """The first JSON object in ``text`` (plain, in a code fence, or surrounded by prose); None if there is none."""
    text = (text or "").strip()
    candidates = [text]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


@dataclass
class Stats:
    """What a ticket cost: model calls, tokens and time waiting for the model."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_seconds: float = 0.0
    repairs: int = 0  # replies that were not valid JSON and had to be asked for again

    def to_dict(self) -> dict:
        return {"llm_calls": self.llm_calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "llm_seconds": round(self.llm_seconds, 2), "repairs": self.repairs}


class JsonCaller:
    """``ask`` returns the JSON object the model replied with: one repair attempt, then ``AgentError``.

    A failed model call (``LLMError``) is not caught here; the agent decides what to do (it escalates to a human).
    """

    def __init__(self, llm, stats: Stats) -> None:
        self._llm = llm
        self.stats = stats

    def ask(self, system: str, user: str, *, max_output_tokens: int = 1500, label: str = "reply") -> dict:
        prompt = user
        for attempt in (1, 2):
            result = self._llm.generate(system, prompt, max_output_tokens=max_output_tokens, json_mode=True)
            self.stats.llm_calls += 1
            self.stats.input_tokens += result.input_tokens
            self.stats.output_tokens += result.output_tokens
            self.stats.llm_seconds += result.seconds
            data = extract_json(result.text)
            if data is not None and (not result.truncated or attempt == 2):
                return data
            if attempt == 1:
                self.stats.repairs += 1
                prompt = user + REPAIR_NOTE
                if result.truncated:
                    max_output_tokens *= 2
        raise AgentError(f"The language model did not return valid JSON ({label}).")
