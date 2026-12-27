"""The agent: perceive -> (think -> act -> observe) x n -> reply / refund / cancel / escalate -> remember.

The language model makes the judgement calls (what the customer wants, which tool next, how to word the reply). Plain code
makes everything that must not depend on the model: the tools' guardrails, the step limit, "no finishing before the customer
has been answered", refusing repeated actions, the memory, and the fail-safe: a ticket the agent cannot resolve is handed
to a human, so a customer is never left without an answer.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date

from shopassist import prompts
from shopassist.db import Store
from shopassist.jsonio import AgentError, JsonCaller, Stats
from shopassist.llm import LLMError
from shopassist.memory import LongTermMemory, ShortTermMemory, Step
from shopassist.perception import Ticket, perceive
from shopassist.tools import TicketContext, ToolBox

FINISH = "finish"
MAX_EMAIL_CHARS = 6000
Listener = Callable[[str, object], None]


@dataclass
class TicketResult:
    ticket: Ticket
    outcome: str = "none"  # refund | cancel | escalate | reply | none
    stopped: str = "resolved"  # resolved | max_steps | error | failsafe
    steps: list[Step] = field(default_factory=list)
    reply: str | None = None
    refunds: list[dict] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    escalation: dict | None = None
    blocked: list[str] = field(default_factory=list)  # guardrail refusals
    error: str | None = None
    error_kind: str | None = None
    stats: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def tool_calls(self) -> int:
        return sum(s.action not in (FINISH, "(none)") for s in self.steps)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tool_calls"] = self.tool_calls
        return data


def outcome_text(result: TicketResult) -> str:
    if result.refunds:
        return "refund " + ", ".join(f"${r['amount']:.2f} on {r['order_id']}" for r in result.refunds)
    if result.cancelled:
        return "cancelled " + ", ".join(result.cancelled)
    if result.escalation:
        return f"escalated ({result.escalation['reason'][:80]})"
    return "replied" if result.reply else "no action"


class SupportAgent:
    def __init__(
        self,
        llm,
        store: Store,
        *,
        today: Callable[[], date] = date.today,
        max_steps: int = 8,
        on_event: Listener | None = None,
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must be at least 2")
        self.llm = llm
        self.store = store
        self._today = today
        self.max_steps = max_steps
        self._emit = on_event or (lambda kind, payload: None)
        self._counter = 0

    def next_ticket_id(self) -> str:
        self._counter += 1
        return f"T-{self._counter:04d}"

    # ------------------------------------------------------------------------------------------------ one ticket

    def handle(self, sender: str, body: str, ticket_id: str | None = None) -> TicketResult:
        sender = (sender or "").strip().lower()
        body = (body or "").strip()
        if not sender or "@" not in sender:
            raise ValueError("The sender needs an email address.")
        if not body:
            raise ValueError("The email is empty.")
        if len(body) > MAX_EMAIL_CHARS:
            raise ValueError(f"The email is too long ({len(body)} characters; the limit is {MAX_EMAIL_CHARS}).")
        ticket_id = ticket_id or self.next_ticket_id()
        today = self._today()
        started = time.perf_counter()
        stats = Stats()
        caller = JsonCaller(self.llm, stats)
        ctx = TicketContext(ticket_id=ticket_id, sender=sender, store=self.store, today=today)
        toolbox = ToolBox(ctx)
        memory = ShortTermMemory()
        result = TicketResult(ticket=Ticket(ticket_id, sender, body))
        try:
            ticket = perceive(caller, ticket_id, sender, body)
            result.ticket = ticket
            self._emit("perceived", ticket)
            record = toolbox.customer_record()
            self._emit("memory", record.summary)
            result.stopped = self._loop(caller, toolbox, memory, ticket, record.text, today.isoformat())
            if result.stopped == "error" and memory.steps:  # two unreadable replies in a row
                result.error = memory.steps[-1].observation.removeprefix("ERROR: ")
        except LLMError as exc:
            result.stopped, result.error, result.error_kind = "error", exc.message, exc.kind
        except AgentError as exc:
            result.stopped, result.error = "error", str(exc)
        if not ctx.resolved:
            self._failsafe(toolbox, memory, result)
        result.steps = memory.steps
        result.reply, result.refunds, result.cancelled, result.escalation = ctx.reply, ctx.refunds, ctx.cancelled, ctx.escalation
        result.blocked, result.outcome = ctx.blocked, ctx.outcome
        self._remember(ctx, result)
        result.stats = stats.to_dict()
        result.seconds = round(time.perf_counter() - started, 2)
        self._emit("done", result)
        return result

    # ------------------------------------------------------------------------------------------------ think / act / observe

    def _loop(self, caller: JsonCaller, toolbox: ToolBox, memory: ShortTermMemory, ticket: Ticket, record: str, today: str) -> str:
        ctx = toolbox.ctx
        done: set[str] = set()
        failures = 0
        system = prompts.STEP_SYSTEM.format(tools=toolbox.describe())
        for number in range(1, self.max_steps + 1):
            started = time.perf_counter()
            try:
                data = caller.ask(system, prompts.step_prompt(today, ticket, record, memory.text()), max_output_tokens=1500, label="step")
            except AgentError as exc:
                failures += 1
                self._record(memory, Step(number, "", "(none)", {}, f"ERROR: {exc}", f"error: {exc}", ok=False, seconds=time.perf_counter() - started))
                if failures >= 2:
                    return "error"
                continue
            failures = 0
            thought = " ".join(str(data.get("thought") or "").split())[:600]
            action = str(data.get("action") or "").strip().lower()
            args = data.get("input") if data.get("input") is not None else {}
            shown = args if isinstance(args, dict) else {"input": args}
            key = action + json.dumps(args, sort_keys=True, default=str)

            if action == FINISH:
                if ctx.resolved:
                    self._record(memory, Step(number, thought, action, {}, "Finished.", "finished"))
                    return "resolved"
                obs = "You have not answered the customer yet. Use send_reply (or escalate_to_human) before you finish."
                step = Step(number, thought, action, {}, obs, obs, ok=False)
            elif key in done:
                obs = "You already ran exactly this action. Choose a different action, or finish."
                step = Step(number, thought, action, shown, obs, obs, ok=False)
            else:
                done.add(key)
                outcome = toolbox.run(action, args)
                step = Step(number, thought, action, shown, outcome.text, outcome.summary, ok=outcome.ok, blocked=outcome.blocked, seconds=time.perf_counter() - started)
            self._record(memory, step)
        return "max_steps"

    def _record(self, memory: ShortTermMemory, step: Step) -> None:
        memory.add(step)
        self._emit("step", step)

    # ------------------------------------------------------------------------------------------------ fail-safe and memory

    def _failsafe(self, toolbox: ToolBox, memory: ShortTermMemory, result: TicketResult) -> None:
        """The agent could not finish: a human takes over, and the customer is told. Never leave a ticket unanswered."""
        why = result.error or ("step limit reached" if result.stopped == "max_steps" else "no resolution")
        outcome = toolbox.run("escalate_to_human", {"reason": f"Automatic fail-safe: the agent could not resolve this ticket ({why}).", "priority": "normal"})
        result.stopped = "failsafe"
        self._record(memory, Step(len(memory.steps) + 1, "The agent could not finish; handing over to a human.", "escalate_to_human", {"reason": "fail-safe"}, outcome.text, outcome.summary, ok=outcome.ok))
        self._emit("failsafe", why)

    def _remember(self, ctx: TicketContext, result: TicketResult) -> None:
        ticket = result.ticket
        order = ticket.order_id or (ctx.refunds[0]["order_id"] if ctx.refunds else ctx.cancelled[0] if ctx.cancelled else None)
        LongTermMemory(self.store, ctx.today).remember(
            ctx.sender, ctx.ticket_id, ticket.intent, order, ctx.outcome, f"{ticket.summary} -> {outcome_text(result)}"
        )
