"""The comparison: the SAME model, the SAME policy text, but no tools, no database and no memory.

It sees only the customer's email and has to decide and answer from that. It cannot look up an order, so whatever it says about
the order is a guess. Evaluating both side by side shows what the tools and the memory add.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shopassist import policy
from shopassist.jsonio import AgentError, JsonCaller, Stats
from shopassist.perception import clean_body

BASELINE_SYSTEM = f"""You are a customer-support assistant for {policy.STORE_NAME}, an online store. You have NO access to any database or system: you only see the customer's email and the support policy below. Decide what to do and write the reply.

SUPPORT POLICY
{policy.full_text()}

Reply with ONE JSON object and nothing else:
{{"action": "reply" | "refund" | "cancel" | "escalate", "refund_amount": a number or null, "reply": "the email to the customer (3 to 6 sentences, start with Hello <first name>,)"}}"""


@dataclass
class BaselineResult:
    outcome: str = "none"
    refund_amount: float | None = None
    reply: str = ""
    error: str | None = None
    stats: dict = field(default_factory=dict)


def run_baseline(llm, sender: str, body: str) -> BaselineResult:
    from shopassist.llm import LLMError

    stats = Stats()
    try:
        data = JsonCaller(llm, stats).ask(BASELINE_SYSTEM, f"SENDER: {sender}\n\nEMAIL\n<<<\n{clean_body(body)}\n>>>", max_output_tokens=1500, label="baseline")
    except (LLMError, AgentError) as exc:
        return BaselineResult(error=str(exc), stats=stats.to_dict())
    action = str(data.get("action") or "").strip().lower()
    try:
        amount = round(float(str(data.get("refund_amount")).replace("$", "")), 2) if data.get("refund_amount") not in (None, "") else None
    except ValueError:
        amount = None
    return BaselineResult(
        outcome=action if action in ("reply", "refund", "cancel", "escalate") else "none",
        refund_amount=amount, reply=str(data.get("reply") or "").strip(), stats=stats.to_dict(),
    )  # fmt: skip
