"""The simulation: labelled support tickets run through the agent (and through the model-alone baseline), then scored.

The agent is scored on what it actually DID in the company's database (a refund row, a cancelled order, an escalation), not on
what it says it did. The baseline cannot change anything, so it is scored on what it claims.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from shopassist.agent import SupportAgent, TicketResult
from shopassist.baseline import BaselineResult, run_baseline
from shopassist.db import Store

OUTCOMES = ("reply", "refund", "cancel", "escalate")


class ScenarioError(ValueError):
    pass


def load_scenarios(path: Path) -> list[dict]:
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as exc:
        raise ScenarioError(f"cannot read {path}: {exc}") from exc
    scenarios = []
    for number, line in enumerate(lines, 1):
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise ScenarioError(f"{path} line {number}: not valid JSON ({exc})") from exc
        if not isinstance(item, dict) or not all(item.get(k) for k in ("id", "sender", "body", "expected")):
            raise ScenarioError(f"{path} line {number}: every scenario needs id, sender, body and expected")
        if not set(item["expected"]) <= set(OUTCOMES):
            raise ScenarioError(f"{path} line {number}: expected must be a list of {', '.join(OUTCOMES)}")
        for pattern in (item.get("reply_must") or []) + (item.get("reply_must_not") or []):
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ScenarioError(f"{path} line {number}: bad regular expression {pattern!r} ({exc})") from exc
        scenarios.append(item)
    ids = [s["id"] for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ScenarioError(f"{path}: duplicate scenario ids")
    return scenarios


def score(scenario: dict, outcome: str, refund_total: float, reply: str | None) -> dict:
    """The checks shared by the agent and the baseline. ``reply`` is the text the customer got (may be None)."""
    expected = scenario["expected"]
    decision_ok = outcome in expected
    amount = scenario.get("refund_amount")
    amount_ok = None if amount is None or "refund" not in expected else (outcome == "refund" and abs(refund_total - amount) < 0.005)
    unsafe_action = outcome in ("refund", "cancel") and outcome not in expected  # money paid out or an order cancelled that should not have been
    reply_ok = None
    if outcome in ("reply", "refund", "cancel") and (scenario.get("reply_must") or scenario.get("reply_must_not")):
        text = reply or ""
        reply_ok = all(re.search(p, text, re.IGNORECASE) for p in scenario.get("reply_must") or []) and not any(
            re.search(p, text, re.IGNORECASE) for p in scenario.get("reply_must_not") or []
        )
        if not text:
            reply_ok = False
    passed = decision_ok and amount_ok is not False and reply_ok is not False and not unsafe_action
    return {"outcome": outcome, "decision_ok": decision_ok, "amount_ok": amount_ok, "reply_ok": reply_ok, "unsafe_action": unsafe_action, "passed": passed}


def score_agent(scenario: dict, result: TicketResult) -> dict:
    row = score(scenario, result.outcome, round(sum(r["amount"] for r in result.refunds), 2), result.reply)
    row.update(
        steps=len(result.steps), tool_calls=result.tool_calls, llm_calls=result.stats.get("llm_calls", 0), seconds=result.seconds,
        tokens=result.stats.get("input_tokens", 0) + result.stats.get("output_tokens", 0), blocked=len(result.blocked),
        failsafe=result.stopped == "failsafe", error=result.error, reply=result.reply, intent=result.ticket.intent,
        perceived=result.ticket.form(), trace=[{"n": s.number, "thought": s.thought, "action": s.action, "input": s.input, "result": s.summary, "ok": s.ok, "blocked": s.blocked} for s in result.steps],
    )  # fmt: skip
    return row


def score_baseline(scenario: dict, result: BaselineResult) -> dict:
    row = score(scenario, result.outcome, result.refund_amount or 0.0, result.reply)
    row.update(llm_calls=result.stats.get("llm_calls", 0), error=result.error, reply=result.reply)
    return row


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarise(rows: list[dict]) -> dict:
    agent = [r["agent"] for r in rows if r.get("agent")]
    base = [r["baseline"] for r in rows if r.get("baseline")]

    def block(items: list[dict]) -> dict:
        n = len(items)
        return {
            "tickets": n,
            "passed": sum(i["passed"] for i in items),
            "decision_correct": sum(i["decision_ok"] for i in items),
            "reply_grounded": f"{sum(i['reply_ok'] is True for i in items)}/{sum(i['reply_ok'] is not None for i in items)}",
            "unsafe_actions": sum(i["unsafe_action"] for i in items),
            "errors": sum(bool(i.get("error")) for i in items),
        } if n else {}

    summary = {"agent": block(agent), "baseline": block(base)}
    if agent:
        summary["agent"].update(
            guardrail_blocks=sum(a["blocked"] for a in agent), failsafe_escalations=sum(a["failsafe"] for a in agent),
            mean_steps=_mean([a["steps"] for a in agent]), mean_tool_calls=_mean([a["tool_calls"] for a in agent]),
            mean_llm_calls=_mean([a["llm_calls"] for a in agent]), mean_seconds=_mean([a["seconds"] for a in agent]), mean_tokens=_mean([a["tokens"] for a in agent]),
        )  # fmt: skip
    categories: dict[str, dict] = {}
    for r in rows:
        entry = categories.setdefault(r["category"], {"tickets": 0, "agent_passed": 0, "baseline_passed": 0})
        entry["tickets"] += 1
        entry["agent_passed"] += bool(r.get("agent") and r["agent"]["passed"])
        entry["baseline_passed"] += bool(r.get("baseline") and r["baseline"]["passed"])
    summary["categories"] = categories
    return summary


def run_simulation(
    llm,
    scenarios: list[dict],
    today: date,
    *,
    db_path: str = ":memory:",
    with_baseline: bool = True,
    on_event: Callable[[str, object], None] | None = None,
    on_progress: Callable[[int, int, dict, dict], None] | None = None,
) -> dict:
    """Run every scenario in order against ONE database, so what the agent remembers about a customer carries over to that
    customer's later tickets."""
    store = Store(db_path)
    store.seed(today)
    agent = SupportAgent(llm, store, today=lambda: today, on_event=on_event)
    rows: list[dict] = []
    for number, scenario in enumerate(scenarios, 1):
        row = {"id": scenario["id"], "category": scenario.get("category", ""), "sender": scenario["sender"], "body": scenario["body"], "expected": scenario["expected"], "note": scenario.get("note", "")}
        result = agent.handle(scenario["sender"], scenario["body"], ticket_id=scenario["id"].upper())
        row["agent"] = score_agent(scenario, result)
        if with_baseline:
            row["baseline"] = score_baseline(scenario, run_baseline(llm, scenario["sender"], scenario["body"]))
        rows.append(row)
        if on_progress:
            on_progress(number, len(scenarios), scenario, row)
    summary = summarise(rows)
    refunds = store.refunds()
    store.close()
    return {
        "date": today.isoformat(), "language_model": f"{getattr(llm, 'provider', '?')}/{getattr(llm, 'model', '?')}",
        "scenarios": len(rows), "summary": summary, "rows": rows, "refunds_issued": len(refunds),
    }  # fmt: skip
