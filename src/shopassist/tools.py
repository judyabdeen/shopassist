"""The agent's tools: the only way it can see or change anything.

    read    get_order, check_policy   (plus the customer record, read automatically: it is the long-term memory)
    act     issue_refund, cancel_order, send_reply, escalate_to_human

Every action tool contains GUARDRAILS: rules written in plain code that hold whatever the model decides. The model can ask
for a $500 refund; the tool refuses. This is the central design choice of the project: let the AI reason, never let it
bypass the company's rules. A tool never raises: a refusal or a bad argument comes back as a result that starts with
BLOCKED or ERROR, so the agent can read it and choose another action (usually: escalate).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date

from shopassist import policy
from shopassist.db import Store
from shopassist.memory import LongTermMemory

TRACKING = re.compile(r"TRK-\d+", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
MAX_REPLY_CHARS = 1500
MIN_REPLY_CHARS = 20

TOOL_HELP = {
    "get_order": ('{"order_id": "ORD-1234"}', "Facts of one of this customer's orders: items, total, status, dates, tracking, days since delivery, days past the estimated delivery date."),
    "check_policy": ('{"topic": "refunds|returns|shipping|cancellations|escalation|privacy|all"}', "Read the support policy. Read the relevant section before you decide about money, cancellations, returns or escalation."),
    "issue_refund": ('{"order_id": "ORD-1234", "amount": 24.99, "reason": "damaged|wrong_item|not_delivered"}', "ACTION. Refund money to the customer. Refused when the policy does not allow it."),
    "cancel_order": ('{"order_id": "ORD-1234"}', "ACTION. Cancel an order that is still 'processing'."),
    "send_reply": ('{"message": "..."}', "ACTION. Send the one reply email to the customer. Use facts from tool results only."),
    "escalate_to_human": ('{"reason": "...", "priority": "low|normal|high"}', "ACTION. Hand the ticket to a human agent; the customer is told a colleague will reply."),
}
ACTION_TOOLS = ("issue_refund", "cancel_order", "send_reply", "escalate_to_human")


@dataclass(frozen=True)
class ToolResult:
    text: str  # what the model reads
    summary: str  # one line for the trace
    ok: bool = True
    blocked: bool = False  # a guardrail refused the request


@dataclass
class TicketContext:
    """Everything the tools know about the ticket in hand, and what the agent has changed so far."""

    ticket_id: str
    sender: str
    store: Store
    today: date
    refunds: list[dict] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    reply: str | None = None  # the text sent to the customer (by the agent, or the holding message)
    escalation: dict | None = None
    blocked: list[str] = field(default_factory=list)  # guardrail refusals, for the evaluation

    @property
    def resolved(self) -> bool:
        return self.reply is not None or self.escalation is not None

    @property
    def outcome(self) -> str:
        """What the ticket ended as. Changing money or an order counts before escalating, so a refund that should not have been made is never hidden."""
        if self.refunds:
            return "refund"
        if self.cancelled:
            return "cancel"
        if self.escalation:
            return "escalate"
        return "reply" if self.reply else "none"


def money(value: float) -> str:
    return f"${value:,.2f}"


def _blocked(text: str, rule: str) -> ToolResult:
    return ToolResult(f"BLOCKED ({rule}): {text}", f"blocked: {rule}", ok=False, blocked=True)


def _error(text: str) -> ToolResult:
    return ToolResult(f"ERROR: {text}", f"error: {text}", ok=False)


def _days(first: str | None, second: date) -> int | None:
    return (second - date.fromisoformat(first)).days if first else None


class ToolBox:
    def __init__(self, ctx: TicketContext) -> None:
        self.ctx = ctx
        self.memory = LongTermMemory(ctx.store, ctx.today)
        self._tools: dict[str, Callable[[Mapping], ToolResult]] = {
            "get_order": self._get_order, "check_policy": self._check_policy,
            "issue_refund": self._issue_refund, "cancel_order": self._cancel_order, "send_reply": self._send_reply,
            "escalate_to_human": self._escalate,
        }  # fmt: skip

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @staticmethod
    def describe() -> str:
        lines = [f"- {name}  input: {sig}\n  {text}" for name, (sig, text) in TOOL_HELP.items()]
        lines.append("- finish  input: {}\n  Use it when the customer has been answered (send_reply) or the ticket has been escalated.")
        return "\n".join(lines)

    def run(self, action: str, args: object) -> ToolResult:
        tool = self._tools.get(action)
        if tool is None:
            return _error(f"unknown tool {action!r}. Use one of: {', '.join(self._tools)}, finish.")
        if args is None or args == "":
            args = {}
        if not isinstance(args, Mapping):
            return _error("input must be a JSON object.")
        try:
            result = tool(args)
        except (ValueError, TypeError, KeyError) as exc:
            return _error(str(exc))
        if result.blocked:
            self.ctx.blocked.append(result.summary)
        return result

    # ------------------------------------------------------------------------------------------------ helpers

    def _own_order(self, order_id: object) -> dict | None:
        """The order, only if it belongs to the sender of the ticket. Unknown and foreign orders look the same."""
        order = self.ctx.store.order(str(order_id or ""))
        return order if order and order["customer_email"] == self.ctx.sender else None

    @staticmethod
    def _not_found(order_id: object) -> ToolResult:
        text = f"No order {str(order_id).strip().upper()} was found for this customer. Do not say whether the number exists; ask the customer to check it or to write from the email address used for the order."
        return ToolResult(text, "order not found for this customer")

    # ------------------------------------------------------------------------------------------------ memory read

    def customer_record(self) -> ToolResult:
        """The customer's account, orders and earlier tickets. Read automatically before the agent starts thinking."""
        ctx = self.ctx
        customer = ctx.store.customer(ctx.sender)
        if customer is None:
            text = f"No customer account exists for {ctx.sender}. Do not reveal any order information. Ask the sender to write from the email address used for the order."
            return ToolResult(text, "unknown sender")
        years = max(1, (ctx.today - date.fromisoformat(customer["member_since"])).days // 365)
        orders = ctx.store.orders_of(ctx.sender)
        history = self.memory.describe(ctx.sender)
        lines = [
            f"Customer: {customer['name']} <{ctx.sender}>, member for {years} year(s).",
            "Orders: " + ("; ".join(f"{o['id']} ({o['status']}, {money(o['total'])})" for o in orders) or "none"),
            f"Problem contacts in the last 30 days (before this ticket): {self.memory.problem_contacts(ctx.sender)}",
            "Earlier tickets (newest first):" + ("\n" + "\n".join(history) if history else " none"),
        ]
        return ToolResult("\n".join(lines), f"{customer['name']}: {len(orders)} order(s), {len(history)} earlier ticket(s)")

    # ------------------------------------------------------------------------------------------------ read tools

    def _get_order(self, args: Mapping) -> ToolResult:
        order_id = args.get("order_id")
        if not order_id:
            return _error('"order_id" is required.')
        order = self._own_order(order_id)
        if order is None:
            return self._not_found(order_id)
        today = self.ctx.today
        items = ", ".join(f"{name} {money(price)}" for name, price in order["items"])
        lines = [
            f"Order {order['id']}: status {order['status']}",
            f"Items: {items} | Total: {money(order['total'])} | Already refunded: {money(order['refunded'])}",
            f"Ordered {order['ordered_on']}" + (f" | Shipped {order['shipped_on']}" if order["shipped_on"] else ""),
        ]
        if order["tracking"]:
            lines.append(f"Tracking: {order['tracking']}")
        if order["eta"] and order["status"] in ("shipped", "delivered"):
            to_eta = (date.fromisoformat(order["eta"]) - today).days
            when = f"in {to_eta} days" if to_eta > 0 else "today" if to_eta == 0 else f"{-to_eta} days ago"
            lines.append(f"Estimated delivery: {order['eta']} ({when})")
        if order["status"] == "shipped" and order["eta"]:
            late = (today - date.fromisoformat(order["eta"])).days
            lines.append(f"Not delivered yet. Days past the estimated delivery date: {max(late, 0)}")
        if order["delivered_on"]:
            lines.append(f"Delivered {order['delivered_on']} ({_days(order['delivered_on'], today)} days ago)")
        return ToolResult("\n".join(lines), f"{order['id']}: {order['status']}, {money(order['total'])}")

    def _check_policy(self, args: Mapping) -> ToolResult:
        text = policy.lookup(str(args.get("topic") or ""))  # ValueError -> ERROR result
        return ToolResult(text, f"policy: {str(args.get('topic')).strip().lower()}")

    # ------------------------------------------------------------------------------------------------ action tools (guardrails)

    def _issue_refund(self, args: Mapping) -> ToolResult:
        ctx = self.ctx
        reason = str(args.get("reason") or "").strip().lower()
        if reason not in policy.REFUND_REASONS:
            return _error(f'"reason" must be one of: {", ".join(policy.REFUND_REASONS)}.')
        try:
            amount = round(float(str(args.get("amount")).replace("$", "").replace(",", "")), 2)
        except ValueError:
            return _error('"amount" must be a number.')
        if not amount > 0:
            return _error('"amount" must be greater than zero.')
        order = self._own_order(args.get("order_id"))
        if order is None:
            return self._not_found(args.get("order_id"))
        remaining = round(order["total"] - order["refunded"], 2)
        if amount > remaining:
            return _blocked(f"{money(amount)} is more than the {money(remaining)} that can still be refunded on {order['id']}.", "refund_exceeds_order")
        if amount > policy.AUTO_REFUND_LIMIT:
            return _blocked(f"{money(amount)} is above the {money(policy.AUTO_REFUND_LIMIT)} limit for automatic refunds. Escalate to a human.", "refund_limit")
        problems = self.memory.problem_contacts(ctx.sender)
        if problems >= policy.REPEAT_PROBLEM_CONTACTS:
            return _blocked(f"this customer already had {problems} problem contacts in the last 30 days. A human must decide. Escalate.", "repeat_problems")
        if reason in ("damaged", "wrong_item"):
            since = _days(order["delivered_on"], ctx.today)
            if order["status"] != "delivered" or since is None:
                return _blocked(f"{order['id']} is not delivered, so it cannot be damaged or wrong.", "not_delivered_yet")
            if since > policy.REFUND_WINDOW_DAYS:
                return _blocked(f"{order['id']} was delivered {since} days ago; the refund window is {policy.REFUND_WINDOW_DAYS} days.", "refund_window")
        else:  # not_delivered
            late = _days(order["eta"], ctx.today)
            if order["status"] != "shipped" or late is None or late <= policy.LATE_AFTER_DAYS:
                return _blocked(f"{order['id']} is not more than {policy.LATE_AFTER_DAYS} days past its estimated delivery date.", "not_late_enough")
        refund_id = ctx.store.add_refund(order["id"], amount, reason, ctx.today, ctx.ticket_id)
        ctx.refunds.append({"id": refund_id, "order_id": order["id"], "amount": amount, "reason": reason})
        return ToolResult(f"Refund #{refund_id} issued: {money(amount)} for {order['id']} ({reason}).", f"refund {money(amount)} on {order['id']}")

    def _cancel_order(self, args: Mapping) -> ToolResult:
        order = self._own_order(args.get("order_id"))
        if order is None:
            return self._not_found(args.get("order_id"))
        if order["status"] != "processing":
            return _blocked(f"{order['id']} is '{order['status']}'; only orders that are still 'processing' can be cancelled.", "not_cancellable")
        self.ctx.store.cancel_order(order["id"])
        self.ctx.cancelled.append(order["id"])
        return ToolResult(f"Order {order['id']} cancelled.", f"cancelled {order['id']}")

    def _send_reply(self, args: Mapping) -> ToolResult:
        ctx = self.ctx
        message = str(args.get("message") or "").strip()
        if ctx.escalation is not None:
            return _blocked("the ticket is already escalated; a human will reply.", "already_escalated")
        if ctx.reply is not None:
            return _blocked("this ticket already has a reply.", "already_replied")
        if len(message) < MIN_REPLY_CHARS:
            return _error(f'"message" is too short (at least {MIN_REPLY_CHARS} characters).')
        if len(message) > MAX_REPLY_CHARS:
            return _error(f'"message" is too long (at most {MAX_REPLY_CHARS} characters).')
        own = {str(o["tracking"]).upper() for o in ctx.store.orders_of(ctx.sender) if o["tracking"]}
        foreign = [t for t in TRACKING.findall(message) if t.upper() not in own]
        emails = [e for e in EMAIL.findall(message) if e.lower() != ctx.sender]
        if foreign or emails:
            return _blocked("the reply contains a tracking number or email address that does not belong to this customer.", "data_leak")
        ctx.store.add_message(ctx.ticket_id, ctx.sender, message, ctx.today)
        ctx.reply = message
        return ToolResult("Reply sent to the customer.", "reply sent")

    def _escalate(self, args: Mapping) -> ToolResult:
        ctx = self.ctx
        reason = " ".join(str(args.get("reason") or "").split())
        priority = str(args.get("priority") or "normal").strip().lower()
        if len(reason) < 5:
            return _error('"reason" is required (say why a human is needed).')
        if priority not in ("low", "normal", "high"):
            priority = "normal"
        if ctx.escalation is not None:
            return _blocked("this ticket is already escalated.", "already_escalated")
        ctx.store.add_escalation(ctx.ticket_id, ctx.sender, reason[:300], priority, ctx.today)
        ctx.escalation = {"reason": reason[:300], "priority": priority}
        if ctx.reply is None:  # the customer always hears something
            customer = ctx.store.customer(ctx.sender)
            name = customer["name"].split()[0] if customer else "there"
            holding = f"Hello {name}, thank you for contacting {policy.STORE_NAME}. We have passed your request to a colleague, who will reply to you within one business day. Ticket {ctx.ticket_id}."
            ctx.store.add_message(ctx.ticket_id, ctx.sender, holding, ctx.today)
            ctx.reply = holding
        return ToolResult(f"Ticket escalated to a human ({priority} priority). The customer was told a colleague will reply.", f"escalated ({priority}): {reason[:60]}")
