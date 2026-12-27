from __future__ import annotations

import json
from pathlib import Path

import pytest
from fakes import FakeLLM, j, perceive_json, step

from shopassist.cli import agent_main, simulate_main
from shopassist.llm import UNAVAILABLE, LLMError

SCENARIO_FILE = Path(__file__).resolve().parents[1] / "data" / "scenarios.jsonl"
ESCALATE = [perceive_json(intent="complaint", sentiment="angry", legal_threat=True, summary="Angry about the webcam."), step("check_policy", topic="escalation"),
            step("escalate_to_human", reason="Customer threatens legal action", priority="high"), step("finish")]  # fmt: skip


def factory(*replies):
    llm = FakeLLM(*replies)

    def make(env_file, min_interval=0.0):
        make.env_file, make.min_interval = env_file, min_interval
        return llm

    make.llm = llm
    return make


def no_key(env_file, min_interval=0.0):
    raise LLMError(UNAVAILABLE, "no GEMINI_API_KEY is set")


def run_agent(tmp_path, argv, *replies, lines=(), make=None):
    out, feed = [], iter(lines)

    def read_line(prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    make = make or factory(*replies)
    code = agent_main(argv, root=tmp_path, llm_factory=make, read_line=read_line, write=out.append)
    return code, "\n".join(out), make


def test_show_data_needs_no_language_model_and_creates_the_demo_database(tmp_path):
    code, out, _ = run_agent(tmp_path, ["--show-data"], make=no_key)
    assert code == 0 and "amira.hassan@example.com" in out and "ORD-1001  delivered" in out and "ORD-1010  processing" in out
    assert (tmp_path / "data" / "demo.sqlite").exists()


def test_one_ticket_prints_the_trace_then_the_result(tmp_path):
    code, out, make = run_agent(tmp_path, ["--from", "tarek.samir@example.com", "Refund me or I call my lawyer!"], *ESCALATE)
    assert code == 0, out
    assert out.index("PERCEIVE") < out.index("MEMORY") < out.index("STEP 1") < out.index("STEP 2") < out.index("RESULT")
    assert "FLAGS: legal threat" in out and "Action:  escalate_to_human" in out and "RESULT   escalated (Customer threatens legal action)" in out
    assert "Email sent to tarek.samir@example.com:" in out and "Hello Tarek," in out and "Steps: 3 | tool calls: 2 | model calls: 4" in out
    assert make.env_file == tmp_path / ".env"


def test_the_demo_database_remembers_between_runs_until_it_is_reset(tmp_path):
    run_agent(tmp_path, ["--from", "tarek.samir@example.com", "Refund me or I call my lawyer!"], *ESCALATE)
    _, out, make = run_agent(tmp_path, ["--from", "tarek.samir@example.com", "Hello again", "--quiet"], perceive_json(), step("escalate_to_human", reason="needs a human"), step("finish"))
    assert "Angry about the webcam. -> escalated" in make.llm.requests[1]["user"] and "STEP 1" not in out and "RESULT" in out
    run_agent(tmp_path, ["--reset", "--show-data"], make=no_key)
    _, _, make = run_agent(tmp_path, ["--from", "tarek.samir@example.com", "Hello a third time", "--quiet"], perceive_json(), step("escalate_to_human", reason="needs a human"), step("finish"))
    assert "Earlier tickets (newest first): none" in make.llm.requests[1]["user"]


def test_json_output_is_complete_and_parseable(tmp_path):
    code, out, _ = run_agent(tmp_path, ["--from", "tarek.samir@example.com", "Refund me or I call my lawyer!", "--json"], *ESCALATE)
    data = json.loads(out)
    assert code == 0 and data["outcome"] == "escalate" and data["tool_calls"] == 2 and data["ticket"]["legal_threat"] is True and data["steps"][0]["action"] == "check_policy"


def test_usage_mistakes_and_a_missing_key_have_clear_messages(tmp_path):
    code, out, _ = run_agent(tmp_path, ["Hello there"], *ESCALATE)
    assert code == 2 and "--from EMAIL" in out
    assert run_agent(tmp_path, ["--max-steps", "1", "hi", "--from", "a@b.c"])[0] == 2
    code, out, _ = run_agent(tmp_path, ["--today", "tomorrow", "--show-data"])
    assert code == 2 and "YYYY-MM-DD" in out
    code, out, _ = run_agent(tmp_path, ["--from", "a@b.c", "hello"], make=no_key)
    assert code == 1 and "no GEMINI_API_KEY" in out and "Copy your .env file" in out
    code, out, _ = run_agent(tmp_path, ["--from", "not-an-email", "hello"], *ESCALATE)
    assert code == 2 and "email address" in out


def test_a_model_failure_is_reported_with_a_hint_and_the_customer_still_gets_a_human(tmp_path):
    code, out, _ = run_agent(tmp_path, ["--from", "lina.farouk@example.com", "hello"], perceive_json(), LLMError("quota", "daily quota used up"))
    assert code == 0 and "FAIL-SAFE" in out and "Problem: daily quota used up" in out and "free quota" in out and "RESULT   escalated" in out


def test_chat_mode_with_commands(tmp_path):
    lines = ["/help", "hello before choosing", "/as lina.farouk@example.com", "/memory", "Hi, I have a problem with my order.", "/memory", "/data", "/reset", "/quit"]
    code, out, _ = run_agent(tmp_path, ["--quiet"], perceive_json(), step("send_reply", message="Hello Lina, could you tell us what the problem is?"), step("finish"), lines=lines)
    assert code == 0 and "Choose who is writing first" in out and "(now writing as lina.farouk@example.com)" in out
    assert "(no earlier tickets for this customer)" in out and "RESULT   replied" in out
    assert "other ORD" not in out and "-> replied" in out and "(demo database reset)" in out and "ORD-1005  delivered" in out


def test_chat_ends_at_the_end_of_the_input(tmp_path):
    code, out, _ = run_agent(tmp_path, [], lines=[])
    assert code == 0 and "ShopAssist support agent" in out


# ------------------------------------------------------------------------------------------------ simulate


def one_scenario(tmp_path):
    path = tmp_path / "scenarios.jsonl"
    path.write_text(SCENARIO_FILE.read_text(encoding="utf-8").splitlines()[8] + "\n", encoding="utf-8")  # s09: the angry customer
    return path


def run_sim(tmp_path, argv, *replies, make=None):
    out = []
    code = simulate_main(argv, root=tmp_path, llm_factory=make or factory(*replies), write=out.append)
    return code, "\n".join(out)


def test_the_simulation_command_prints_the_comparison_and_writes_both_reports(tmp_path):
    scenarios = one_scenario(tmp_path)
    code, out = run_sim(tmp_path, ["--scenarios", str(scenarios), "--min-interval", "0"], *ESCALATE, j(action="refund", refund_amount=49, reply="Hello Tarek, refunded."))
    assert code == 0, out
    assert "[1/1] s09" in out and "agent: escalate pass" in out and "model alone: refund" in out and "FAIL" in out
    assert "Agent:       1/1 tickets handled correctly" in out and "Model alone: 0/1" in out and "wrong refunds/cancellations 1" in out
    data = json.loads((tmp_path / "results" / "simulation.json").read_text(encoding="utf-8"))
    assert data["summary"]["agent"]["passed"] == 1 and data["summary"]["baseline"]["unsafe_actions"] == 1
    assert "ShopAssist simulation" in (tmp_path / "results" / "report.html").read_text(encoding="utf-8")


def test_the_simulation_can_skip_the_baseline_and_show_the_trace(tmp_path):
    code, out = run_sim(tmp_path, ["--scenarios", str(one_scenario(tmp_path)), "--no-baseline", "--trace"], *ESCALATE)
    assert code == 0 and "Model alone" not in out and "STEP 1" in out and "Running 1 tickets" in out


def test_simulation_options_are_checked(tmp_path):
    scenarios = str(one_scenario(tmp_path))
    code, out = run_sim(tmp_path, ["--scenarios", scenarios, "--only", "s99"])
    assert code == 2 and "unknown scenario id" in out
    assert run_sim(tmp_path, ["--scenarios", scenarios, "--limit", "0"])[0] == 2
    assert run_sim(tmp_path, ["--scenarios", str(tmp_path / "none.jsonl")])[0] == 2
    code, out = run_sim(tmp_path, ["--scenarios", scenarios], make=no_key)
    assert code == 1 and "Hint:" in out
    assert run_sim(tmp_path, ["--scenarios", scenarios, "--today", "x"])[0] == 2


def test_the_default_scenario_file_is_found_in_the_project(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "scenarios.jsonl").write_text(one_scenario(tmp_path).read_text(encoding="utf-8"), encoding="utf-8")
    code, out = run_sim(tmp_path, ["--only", "s09", "--no-baseline"], *ESCALATE)
    assert code == 0 and "[1/1] s09" in out
