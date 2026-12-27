"""The agent's two memories.

* short-term: the steps taken on the ticket in hand (thought, action, result), shown to the model at every step
* long-term: what happened on every earlier ticket of the customer, kept in the database (``interactions`` table).
  The program reads it before the agent starts thinking and writes to it when a ticket is closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from shopassist.db import Store
from shopassist.policy import PROBLEM_INTENTS

HISTORY_LIMIT = 5
MAX_OBSERVATION_CHARS = 1800  # per step in the history the model sees


@dataclass
class Step:
    number: int
    thought: str
    action: str
    input: dict
    observation: str
    summary: str
    ok: bool = True
    blocked: bool = False  # a guardrail refused the action
    seconds: float = 0.0


@dataclass
class ShortTermMemory:
    steps: list[Step] = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    def text(self) -> str:
        import json

        if not self.steps:
            return "(none yet)"
        blocks = []
        for s in self.steps:
            shown = s.observation if len(s.observation) <= MAX_OBSERVATION_CHARS else s.observation[:MAX_OBSERVATION_CHARS] + " ..."
            blocks.append(f"Step {s.number}\nThought: {s.thought}\nAction: {s.action} {json.dumps(s.input, ensure_ascii=False)}\nResult: {shown}")
        return "\n\n".join(blocks)


class LongTermMemory:
    def __init__(self, store: Store, today: date) -> None:
        self._store = store
        self._today = today

    def recall(self, email: str, days: int = 90, limit: int = HISTORY_LIMIT) -> list[dict]:
        return self._store.interactions(email, since=self._today - timedelta(days=days), limit=limit)

    def problem_contacts(self, email: str, days: int = 30) -> int:
        rows = self._store.interactions(email, since=self._today - timedelta(days=days), limit=200)
        return sum(r["intent"] in PROBLEM_INTENTS for r in rows)

    def remember(self, email: str, ticket_id: str | None, intent: str, order_id: str | None, outcome: str, summary: str) -> None:
        self._store.add_interaction(email, ticket_id, self._today, intent, order_id, outcome, summary)

    def describe(self, email: str, days: int = 90) -> list[str]:
        lines = []
        for row in self.recall(email, days):
            ago = (self._today - date.fromisoformat(row["on_date"])).days
            order = f" {row['order_id']}" if row["order_id"] else ""
            lines.append(f"- {row['on_date']} ({ago} days ago) {row['intent']}{order} -> {row['outcome']}: {row['summary']}")
        return lines
