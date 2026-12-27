"""Stand-ins for the language model and the HTTP layer, so every test runs without a network."""

from __future__ import annotations

import json

from shopassist.llm import LLMResult


def j(**data) -> str:
    return json.dumps(data)


def step(action, thought="because", **input_) -> str:
    return j(thought=thought, action=action, input=input_)


def perceive_json(**over) -> str:
    base = {"intent": "other", "order_id": None, "urgency": "medium", "sentiment": "neutral", "legal_threat": False, "suspicious": False, "summary": "The customer writes."}
    return j(**{**base, **over})


class FakeLLM:
    """Replies with scripted texts (or the result of a function of the request, or an exception to raise)."""

    provider = "fake"
    model = "fake-1"

    def __init__(self, *replies, truncated=False, strict=True):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.truncated = truncated
        self.strict = strict

    def generate(self, system, user, *, max_output_tokens=1500, json_mode=True):
        self.requests.append({"system": system, "user": user, "max": max_output_tokens, "json": json_mode})
        if not self.replies:
            raise AssertionError("the agent made a model call the test did not expect")
        reply = self.replies.pop(0) if (len(self.replies) > 1 or self.strict) else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        text = reply(system, user) if callable(reply) else reply
        return LLMResult(text=text, model=self.model, input_tokens=100, output_tokens=30, seconds=0.01, truncated=self.truncated)


class FakeResponse:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code = status
        self._data = data
        self.headers = headers or {}

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


def gemini_ok(text="{}", prompt=10, out=5, thoughts=0, finish="STOP"):
    return FakeResponse(200, {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": prompt, "candidatesTokenCount": out, "thoughtsTokenCount": thoughts},
    })  # fmt: skip


def gemini_error(status, message="boom", headers=None):
    return FakeResponse(status, {"error": {"message": message}}, headers)
