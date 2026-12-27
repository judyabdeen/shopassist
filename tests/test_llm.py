from __future__ import annotations

import pytest
import requests
from fakes import FakeResponse, gemini_error, gemini_ok

from shopassist import llm as llm_module
from shopassist.llm import GeminiClient, LLMError, load_env, make_llm


class Post:
    """A fake requests.post that returns scripted responses and remembers the calls."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def client(post, **kw):
    sleeps = []
    c = GeminiClient("SECRET-KEY", "m1", fallback_models=kw.pop("fallback_models", ("m2",)), post=post, sleep=sleeps.append, **kw)
    c.sleeps = sleeps
    return c


def test_the_request_follows_the_documented_format_and_the_answer_is_read():
    post = Post(gemini_ok("hello", prompt=11, out=4, thoughts=6))
    result = client(post).generate("be brief", "hi", max_output_tokens=500)
    call = post.calls[0]
    assert call["url"].endswith("/v1beta/models/m1:generateContent") and "SECRET-KEY" not in call["url"]
    assert call["headers"]["x-goog-api-key"] == "SECRET-KEY"
    body = call["json"]
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief" and body["contents"][0]["parts"][0]["text"] == "hi"
    assert body["generationConfig"] == {"maxOutputTokens": 500, "responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": "low"}}
    assert (result.text, result.model, result.input_tokens, result.output_tokens) == ("hello", "m1", 11, 10)


def test_json_mode_and_thinking_can_be_off():
    post = Post(gemini_ok("x"))
    client(post, thinking_level=None).generate("", "hi", json_mode=False)
    assert post.calls[0]["json"]["generationConfig"] == {"maxOutputTokens": 1500} and "systemInstruction" not in post.calls[0]["json"]


def test_a_rate_limit_is_waited_out_and_retried_with_the_providers_delay():
    post = Post(gemini_error(429, "slow down", {"retry-after": "4"}), gemini_ok("ok"))
    c = client(post)
    assert c.generate("", "hi").text == "ok" and c.sleeps == [4.0] and len(post.calls) == 2


def test_a_busy_model_is_retried_with_growing_delays_then_the_next_model_answers():
    post = Post(gemini_error(503), gemini_error(503), gemini_error(503), gemini_ok("from m2"))
    c = client(post)
    result = c.generate("", "hi")
    assert result.text == "from m2" and result.model == "m2" and c.sleeps == [2.0, 4.0]
    assert post.calls[3]["url"].endswith("models/m2:generateContent")


def test_a_wait_that_is_too_long_moves_on_to_the_next_model_at_once():
    post = Post(gemini_error(429, "wait", {"retry-after": "120"}), gemini_ok("m2 answers"))
    c = client(post)
    assert c.generate("", "hi").text == "m2 answers" and c.sleeps == []


def test_a_model_that_refuses_an_optional_setting_is_asked_again_without_it():
    post = Post(gemini_error(400, "Unknown name thinkingConfig"), gemini_error(400, "responseMimeType is not supported"), gemini_ok("fine"))
    c = client(post)
    assert c.generate("", "hi").text == "fine"
    assert "thinkingConfig" not in post.calls[1]["json"]["generationConfig"] and "responseMimeType" not in post.calls[2]["json"]["generationConfig"]


def test_a_bad_key_stops_at_once_and_the_key_never_appears_in_a_message():
    post = Post(gemini_error(400, "API key not valid. Please pass a valid API key. SECRET-KEY"))
    with pytest.raises(LLMError) as caught:
        client(post).generate("", "hi")
    assert caught.value.kind == "auth" and "SECRET-KEY" not in caught.value.message and len(post.calls) == 1
    assert "GEMINI_API_KEY" in caught.value.hint


def test_network_problems_are_retried_and_then_reported():
    post = Post(*[requests.ConnectionError("down")] * 6)
    c = client(post)
    with pytest.raises(LLMError) as caught:
        c.generate("", "hi")
    assert caught.value.kind == "network" and len(post.calls) == 6


def test_a_timeout_is_a_timeout():
    with pytest.raises(LLMError) as caught:
        client(Post(*[requests.Timeout()] * 6)).generate("", "hi")
    assert caught.value.kind == "timeout"


def test_an_answer_that_is_all_thinking_is_an_error_not_an_empty_string():
    empty = FakeResponse(200, {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]})
    with pytest.raises(LLMError) as caught:
        client(Post(empty, empty), fallback_models=()).generate("", "hi")
    assert caught.value.kind == "empty" and "thinking" in caught.value.message


def test_a_blocked_prompt_and_thought_parts_are_handled():
    blocked = FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(LLMError) as caught:
        client(Post(blocked, blocked)).generate("", "hi")
    assert caught.value.kind == "blocked"
    thought = FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "answer"}]}, "finishReason": "STOP"}]})
    assert client(Post(thought)).generate("", "hi").text == "answer"


def test_a_daily_quota_is_told_apart_from_a_per_minute_limit():
    post = Post(gemini_error(429, "Quota exceeded for metric ... per day"), gemini_error(429, "Quota exceeded ... per day"))
    with pytest.raises(LLMError) as caught:
        client(post).generate("", "hi")
    assert caught.value.kind == "quota"


def test_calls_are_spaced_by_min_interval():
    ticks = iter([0.0, 0.0, 0.1, 0.5, 0.5, 0.5, 0.6])
    sleeps = []
    c = GeminiClient("k", "m1", fallback_models=(), post=Post(gemini_ok("a"), gemini_ok("b")), sleep=sleeps.append, clock=lambda: next(ticks), min_interval=3.0)
    c.generate("", "one")
    c.generate("", "two")
    assert sleeps == [pytest.approx(2.5)]


def test_env_files_are_read_without_printing_anything(tmp_path, capsys):
    path = tmp_path / ".env"
    path.write_text("﻿# comment\nGEMINI_API_KEY='abc123'\nGEMINI_MODEL = gemini-x\n\nBROKEN LINE\nEMPTY=\n", encoding="utf-8")
    assert load_env(path) == {"GEMINI_API_KEY": "abc123", "GEMINI_MODEL": "gemini-x", "EMPTY": ""}
    assert load_env(tmp_path / "missing") == {} and capsys.readouterr().out == ""


def test_make_llm_reads_the_environment_and_refuses_missing_or_placeholder_keys(tmp_path):
    path = tmp_path / ".env"
    path.write_text("GEMINI_API_KEY=real-key\nGEMINI_MODEL=gemini-a\nGEMINI_FALLBACK_MODEL=gemini-b, gemini-c\nGEMINI_THINKING_LEVEL=minimal\n", encoding="utf-8")
    made = make_llm(path, environ={})
    assert made.model == "gemini-a" and made._models == ["gemini-a", "gemini-b", "gemini-c"] and made._thinking == "minimal"
    assert "real-key" not in repr(made)
    assert make_llm(path, environ={"GEMINI_MODEL": "gemini-z"}).model == "gemini-z"  # the process environment wins
    for text in ("", "GEMINI_API_KEY=\n", "GEMINI_API_KEY=your_key_here\n"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(LLMError) as caught:
            make_llm(path, environ={})
        assert caught.value.kind == "unavailable" and ".env" in caught.value.hint
    path.write_text("GEMINI_API_KEY=k\nGEMINI_THINKING_LEVEL=default\n", encoding="utf-8")
    assert make_llm(path, environ={})._thinking is None


def test_module_exports_the_defaults_the_regLens_project_uses():
    assert llm_module.DEFAULT_MODEL == "gemini-3.5-flash" and llm_module.DEFAULT_FALLBACK == "gemini-3.1-flash-lite"
