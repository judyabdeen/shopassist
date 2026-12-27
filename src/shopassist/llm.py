"""A small client for the Google Gemini API (plain REST), with retries and a fallback model.

The request format is the one documented for ``generateContent``:
  * the API key travels in the ``x-goog-api-key`` header, never in the URL;
  * Gemini 3 models "think" before answering and the thinking tokens count against ``maxOutputTokens``, so a small limit
    can give an empty answer; ``thinkingConfig.thinkingLevel`` controls how much;
  * ``responseMimeType: application/json`` makes the model answer with JSON only (the agent talks to the model in JSON).

The agent only needs ``generate(system, user, ...) -> LLMResult``; tests plug in a fake with the same method.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import requests

BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_FALLBACK = "gemini-3.1-flash-lite"
DEFAULT_THINKING = "low"
TRANSIENT = (429, 500, 502, 503, 504, 529)

# kinds of failure (the command line picks a hint for each)
AUTH, QUOTA, RATE_LIMITED, OVERLOADED, NETWORK, TIMEOUT, BAD_REQUEST, EMPTY, BLOCKED, UNAVAILABLE, UNKNOWN = (
    "auth", "quota", "rate_limited", "overloaded", "network", "timeout", "bad_request", "empty", "blocked", "unavailable", "unknown",
)  # fmt: skip

HINTS = {
    AUTH: "Check GEMINI_API_KEY in the .env file.",
    QUOTA: "The free quota of this model is used up for today. Try again later or set another GEMINI_MODEL.",
    RATE_LIMITED: "Too many requests per minute. Wait a minute, or run with --min-interval 5.",
    OVERLOADED: "The provider is busy. Try again in a moment.",
    NETWORK: "The API could not be reached. Check the internet connection, VPN or firewall.",
    TIMEOUT: "The API did not answer in time. Try again.",
    BAD_REQUEST: "The model name may be wrong. Check GEMINI_MODEL in the .env file.",
    EMPTY: "The model returned no text. Set GEMINI_THINKING_LEVEL=minimal in the .env file.",
    BLOCKED: "The provider's safety filter refused the request.",
    UNAVAILABLE: "Copy your .env file into this folder (see .env.example).",
}


class LLMError(Exception):
    def __init__(self, kind: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retry_after = retry_after

    @property
    def hint(self) -> str:
        return HINTS.get(self.kind, "Try again in a moment.")


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    truncated: bool = False


def load_env(path: Path) -> dict[str, str]:
    """Read ``KEY=value`` lines from a .env file. Missing file -> {}. Values are never printed anywhere."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _scrub(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


class GeminiClient:
    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        *,
        fallback_models: tuple[str, ...] = (DEFAULT_FALLBACK,),
        thinking_level: str | None = DEFAULT_THINKING,
        max_attempts: int = 3,
        base_delay: float = 2.0,
        max_delay: float = 30.0,
        min_interval: float = 0.0,
        timeout: tuple[float, float] = (10.0, 120.0),
        post: Callable[..., requests.Response] = requests.post,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key:
            raise LLMError(UNAVAILABLE, "no GEMINI_API_KEY")
        self._key = api_key
        self.model = model.removeprefix("models/")
        self._models = [self.model] + [m.removeprefix("models/") for m in fallback_models if m and m != model]
        self._thinking = thinking_level
        self._attempts = max(1, max_attempts)
        self._base_delay, self._max_delay = base_delay, max_delay
        self._min_interval = min_interval
        self._timeout = timeout
        self._post, self._sleep, self._clock = post, sleep, clock
        self._last_start: float | None = None

    def __repr__(self) -> str:  # never show the key
        return f"GeminiClient(model={self.model!r})"

    # ------------------------------------------------------------------------------------------------ the request

    def _body(self, system: str, user: str, max_output_tokens: int, json_mode: bool, drop: set[str]) -> dict:
        config: dict = {"maxOutputTokens": max_output_tokens}
        if json_mode and "json" not in drop:
            config["responseMimeType"] = "application/json"
        if self._thinking and "thinking" not in drop:
            config["thinkingConfig"] = {"thinkingLevel": self._thinking}
        body: dict = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": config}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    def _pace(self) -> None:
        if self._min_interval > 0 and self._last_start is not None:
            wait = self._min_interval - (self._clock() - self._last_start)
            if wait > 0:
                self._sleep(wait)
        self._last_start = self._clock()

    def _send(self, model: str, body: dict) -> Mapping:
        url = f"{BASE_URL}/v1beta/models/{quote(model, safe='-._')}:generateContent"
        headers = {"x-goog-api-key": self._key, "Content-Type": "application/json"}
        try:
            response = self._post(url, headers=headers, json=body, timeout=self._timeout)
        except requests.Timeout as exc:
            raise LLMError(TIMEOUT, f"no answer within {self._timeout[1]:.0f} seconds") from exc
        except requests.RequestException as exc:
            raise LLMError(NETWORK, f"could not reach the Gemini API ({type(exc).__name__})") from exc
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.status_code == 200 and isinstance(data, Mapping):
            return data
        raise self._classify(response.status_code, data, response.headers or {})

    def _classify(self, status: int, data: object, headers: Mapping) -> LLMError:
        error = data.get("error") if isinstance(data, Mapping) else None
        message = _scrub(" ".join(str((error or {}).get("message", f"HTTP {status}")).split())[:300], self._key)
        lowered = message.lower()
        retry_after = None
        try:
            retry_after = float(headers.get("retry-after")) if headers.get("retry-after") else None
        except (TypeError, ValueError):
            pass
        if status in (401, 403) or "api key not valid" in lowered:
            return LLMError(AUTH, message)
        if status == 429:
            daily = "per day" in lowered or "perday" in lowered.replace("_", "").replace(" ", "")
            return LLMError(QUOTA if daily else RATE_LIMITED, message, retry_after)
        if status in TRANSIENT:
            return LLMError(OVERLOADED, message, retry_after)
        if status in (400, 404, 413, 422):
            return LLMError(BAD_REQUEST, message)
        return LLMError(UNKNOWN, message)

    @staticmethod
    def _parse(data: Mapping, model: str, seconds: float) -> LLMResult:
        feedback = data.get("promptFeedback") or {}
        if isinstance(feedback, Mapping) and feedback.get("blockReason"):
            raise LLMError(BLOCKED, f"Gemini refused the prompt ({feedback['blockReason']})")
        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], Mapping):
            raise LLMError(EMPTY, "Gemini returned no answer")
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p["text"] for p in parts if isinstance(p, Mapping) and isinstance(p.get("text"), str) and not p.get("thought")).strip()
        if not text:
            if finish == "MAX_TOKENS":
                raise LLMError(EMPTY, "Gemini used the whole output limit for thinking and wrote no answer")
            if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
                raise LLMError(BLOCKED, f"Gemini stopped without an answer ({finish})")
            raise LLMError(EMPTY, f"Gemini returned an empty answer (finishReason={finish})")
        meta = data.get("usageMetadata") or {}
        return LLMResult(
            text=text, model=model, input_tokens=int(meta.get("promptTokenCount") or 0),
            output_tokens=int(meta.get("candidatesTokenCount") or 0) + int(meta.get("thoughtsTokenCount") or 0),
            seconds=seconds, truncated=finish == "MAX_TOKENS",
        )  # fmt: skip

    # ------------------------------------------------------------------------------------------------ the call

    def generate(self, system: str, user: str, *, max_output_tokens: int = 1500, json_mode: bool = True) -> LLMResult:
        """One answer. Transient failures are retried; any other failure moves to the next model; at the end one LLMError."""
        last: LLMError | None = None
        for model in self._models:
            drop: set[str] = set()
            attempt = 0
            while attempt < self._attempts:
                attempt += 1
                self._pace()
                started = self._clock()
                try:
                    data = self._send(model, self._body(system, user, max_output_tokens, json_mode, drop))
                    return self._parse(data, model, self._clock() - started)
                except LLMError as exc:
                    last = exc
                    if exc.kind == AUTH:
                        raise
                    message = exc.message.lower()
                    if exc.kind == BAD_REQUEST:  # a model that refuses an optional setting: repeat without it
                        option = next((o for o, words in (("json", ("responsemimetype", "mime")), ("thinking", ("thinking",))) if o not in drop and any(w in message for w in words)), None)
                        if option:
                            drop.add(option)
                            attempt -= 1
                            continue
                        break
                    if exc.kind in (RATE_LIMITED, OVERLOADED, TIMEOUT, NETWORK) and attempt < self._attempts:
                        delay = exc.retry_after if exc.retry_after is not None else self._base_delay * 2 ** (attempt - 1)
                        if delay > self._max_delay:
                            break  # asked to wait too long: try the next model
                        self._sleep(delay)
                        continue
                    break
        assert last is not None
        raise last


def make_llm(env_file: Path | None = None, environ: Mapping[str, str] | None = None, **options) -> GeminiClient:
    """The client configured from ``.env`` (same variable names as the RegLens project) and the process environment."""
    import os

    values = dict(load_env(env_file) if env_file else {})
    values.update({k: v for k, v in (os.environ if environ is None else environ).items() if k.startswith("GEMINI_")})
    key = values.get("GEMINI_API_KEY", "").strip()
    if not key or re.fullmatch(r"(your|paste)[-_ a-z]*", key.lower()):
        raise LLMError(UNAVAILABLE, "no GEMINI_API_KEY is set")
    thinking = values.get("GEMINI_THINKING_LEVEL", DEFAULT_THINKING).strip().lower()
    fallbacks = tuple(m.strip() for m in values.get("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK).split(",") if m.strip())
    model = values.get("GEMINI_MODEL", DEFAULT_MODEL).split(",")[0].strip() or DEFAULT_MODEL
    return GeminiClient(key, model, fallback_models=fallbacks, thinking_level=None if thinking in ("", "default", "none") else thinking, **options)
