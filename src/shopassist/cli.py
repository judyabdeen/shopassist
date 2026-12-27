"""The two commands: ``agent_main`` (scripts/run_agent.py) handles tickets, ``simulate_main`` (scripts/simulate.py) runs the evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
import textwrap
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from shopassist.agent import SupportAgent, TicketResult, outcome_text
from shopassist.console import make_console_safe, short_duration
from shopassist.db import Store
from shopassist.llm import LLMError, make_llm
from shopassist.memory import Step
from shopassist.perception import Ticket
from shopassist.report import render_html
from shopassist.simulate import ScenarioError, load_scenarios, run_simulation

ROOT = Path(__file__).resolve().parents[2]
DEMO_DB = Path("data") / "demo.sqlite"
HELP = """Write the customer's email and press Enter. The agent handles it like a support ticket.
  /as EMAIL   choose who is writing (list them with /data)
  /data       show the customers and their orders in the demo database
  /memory     show what the agent remembers about the current customer
  /reset      put the demo database back to its starting state
  /quit       leave"""


def _width() -> int:
    return max(60, min(shutil.get_terminal_size((100, 24)).columns - 2, 110))


def _wrap(text: str, first: str = "", rest: str | None = None) -> str:
    if rest is None:
        rest = " " * len(first)
    return textwrap.fill(" ".join(str(text).split()), width=_width(), initial_indent=first, subsequent_indent=rest) if str(text).strip() else first.rstrip()


def make_listener(write: Callable[[str], None]) -> Callable[[str, object], None]:
    """Prints the agent's work as it happens: this is the trace shown in the demo."""

    def listen(kind: str, payload: object) -> None:
        if kind == "perceived":
            t: Ticket = payload  # type: ignore[assignment]
            flags = [f for f, on in (("legal threat", t.legal_threat), ("suspicious", t.suspicious)) if on]
            write(_wrap(f"intent={t.intent}, order={t.order_id or '-'}, mood={t.sentiment}, urgency={t.urgency}" + (f", FLAGS: {', '.join(flags)}" if flags else "") + (" (model unavailable: regex fallback)" if t.perceived_by == "regex" else ""), "PERCEIVE  ", "          "))
            write(_wrap(t.summary, "          "))
        elif kind == "memory":
            write(_wrap(str(payload), "MEMORY    ", "          "))
        elif kind == "step":
            s: Step = payload  # type: ignore[assignment]
            write(f"\nSTEP {s.number}")
            if s.thought:
                write(_wrap(s.thought, "  Thought: ", "           "))
            shown = json.dumps(s.input, ensure_ascii=False) if s.input else ""
            write(_wrap(f"{s.action} {shown}".strip(), "  Action:  ", "           "))
            write(_wrap(s.summary, "  Result:  " if s.ok else "  Problem: ", "           "))
        elif kind == "failsafe":
            write(f"\nFAIL-SAFE  the agent could not finish ({payload}); a human takes over.")

    return listen


def _show(result: TicketResult, write: Callable[[str], None]) -> None:
    write("\n" + "=" * 90)
    write(f"RESULT   {outcome_text(result)}")
    if result.reply:
        write(f"\nEmail sent to {result.ticket.sender}:")
        write("\n".join(_wrap(line, "  ", "  ") for line in result.reply.splitlines()))
    for line in result.blocked:
        write(f"Guardrail stopped an action: {line}")
    stats = result.stats
    write(f"\nSteps: {len(result.steps)} | tool calls: {result.tool_calls} | model calls: {stats.get('llm_calls', 0)} | tokens in/out: {stats.get('input_tokens', 0):,}/{stats.get('output_tokens', 0):,} | time: {short_duration(result.seconds)}")
    if result.error:
        from shopassist.llm import HINTS

        write(f"Problem: {result.error}")
        write(f"Hint: {HINTS.get(result.error_kind or '', 'Try again in a moment.')}")


def _data_text(store: Store) -> str:
    lines = ["Customers and orders in the demo database:"]
    for c in store.customers():
        orders = store.orders_of(c["email"])
        lines.append(f"  {c['email']}  ({c['name']})")
        for o in orders:
            lines.append(f"      {o['id']}  {o['status']:<10} ${o['total']:.2f}  " + ", ".join(n for n, _ in o["items"]))
    return "\n".join(lines)


def _today_option(value: str | None, write: Callable[[str], None]) -> Callable[[], date] | None:
    if not value:
        return date.today
    try:
        fixed = date.fromisoformat(value)
    except ValueError:
        write(f"Problem: --today {value!r} is not a date; write it as YYYY-MM-DD")
        return None
    return lambda: fixed


def _make_llm(root: Path, args: argparse.Namespace, factory: Callable[..., object], write: Callable[[str], None]):
    try:
        return factory(root / ".env", min_interval=args.min_interval)
    except LLMError as exc:
        write(f"Problem: {exc.message}")
        write(f"Hint: {exc.hint}")
        return None


# ------------------------------------------------------------------------------------------------ run_agent


def _agent_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_agent", description="ShopAssist: a customer-support agent. Give it a customer email; it reads the order data, applies the policy and acts.")
    p.add_argument("message", nargs="?", help="the customer's email text. Omit it to chat.")
    p.add_argument("--from", dest="sender", metavar="EMAIL", help="the customer's email address (see --show-data)")
    p.add_argument("--db", type=Path, default=DEMO_DB, help=f"the demo database (default {DEMO_DB}); created on first use")
    p.add_argument("--reset", action="store_true", help="put the demo database back to its starting state first")
    p.add_argument("--show-data", action="store_true", help="list the demo customers and orders, then exit")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--min-interval", type=float, default=0.0, help="seconds between model calls (helps with free-tier rate limits)")
    p.add_argument("--quiet", action="store_true", help="do not print the agent's steps")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    p.add_argument("--today", help="pretend today is this date (YYYY-MM-DD)")
    return p


def agent_main(
    argv: Sequence[str] | None = None, *, root: Path = ROOT, llm_factory: Callable[..., object] = make_llm,
    read_line: Callable[[str], str] = input, write: Callable[[str], None] = print,
) -> int:  # fmt: skip
    make_console_safe()
    args = _agent_parser().parse_args(argv)
    if args.max_steps < 2:
        write("Problem: --max-steps must be at least 2")
        return 2
    today = _today_option(args.today, write)
    if today is None:
        return 2
    db_path = args.db if args.db.is_absolute() else root / args.db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = Store(db_path)
    if args.reset or store.is_empty():
        store.seed(today())
    if args.show_data:
        write(_data_text(store))
        return 0
    llm = _make_llm(root, args, llm_factory, write)
    if llm is None:
        return 1
    agent = SupportAgent(llm, store, today=today, max_steps=args.max_steps, on_event=None if (args.quiet or args.json) else make_listener(write))
    if args.message is not None:
        if not args.sender:
            write("Problem: say who is writing with --from EMAIL (run with --show-data to see the demo customers)")
            return 2
        return _handle(agent, args.sender, args.message, args, write)
    return _chat(agent, store, args, read_line, write)


def _handle(agent: SupportAgent, sender: str, message: str, args: argparse.Namespace, write: Callable[[str], None]) -> int:
    try:
        result = agent.handle(sender, message)
    except ValueError as exc:
        write(f"Problem: {exc}")
        return 2
    if args.json:
        write(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))
    else:
        _show(result, write)
    return 1 if result.error and result.stopped != "failsafe" else 0


def _chat(agent: SupportAgent, store: Store, args: argparse.Namespace, read_line: Callable[[str], str], write: Callable[[str], None]) -> int:
    sender = (args.sender or "").strip().lower()
    write(f"ShopAssist support agent (language model {getattr(agent.llm, 'provider', '?')}/{getattr(agent.llm, 'model', '?')}).")
    write("Type /data to see the demo customers, /as EMAIL to choose one, /help for commands.\n")
    while True:
        try:
            line = read_line(f"[{sender or 'no customer chosen'}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            write("")
            return 0
        if not line:
            continue
        command = line.lower()
        if command in ("/quit", "/exit", "/q"):
            return 0
        if command == "/help":
            write(HELP)
        elif command == "/data":
            write(_data_text(store))
        elif command.startswith("/as"):
            sender = line[3:].strip().lower()
            write(f"(now writing as {sender})" if sender else "Usage: /as EMAIL")
        elif command == "/memory":
            from shopassist.memory import LongTermMemory

            lines = LongTermMemory(store, agent._today()).describe(sender) if sender else []
            write("\n".join(lines) or "(no earlier tickets for this customer)")
        elif command == "/reset":
            store.seed(agent._today())
            write("(demo database reset)")
        elif not sender:
            write("Choose who is writing first: /as EMAIL")
        else:
            _handle(agent, sender, line, args, write)
            write("")


# ------------------------------------------------------------------------------------------------ simulate


def _sim_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="simulate", description="Run the labelled support tickets through the agent and through the model alone, then score both.")
    p.add_argument("--scenarios", type=Path, default=None, help="scenario file (default data/scenarios.jsonl)")
    p.add_argument("--only", help="comma-separated scenario ids, for example s01,s02")
    p.add_argument("--limit", type=int, help="run only the first N scenarios")
    p.add_argument("--no-baseline", action="store_true", help="skip the model-alone comparison")
    p.add_argument("--trace", action="store_true", help="print every step of every ticket")
    p.add_argument("--out", type=Path, default=None, help="where to write the results (default results/simulation.json)")
    p.add_argument("--html", type=Path, default=None, help="also write an HTML report (default results/report.html)")
    p.add_argument("--min-interval", type=float, default=3.0, help="seconds between model calls (default 3, kind to free-tier limits)")
    p.add_argument("--today", help="pretend today is this date (YYYY-MM-DD)")
    return p


def _pct(n: int, total: int) -> str:
    return f"{n}/{total}" if total else "-"


def simulate_main(
    argv: Sequence[str] | None = None, *, root: Path = ROOT, llm_factory: Callable[..., object] = make_llm, write: Callable[[str], None] = print,
) -> int:  # fmt: skip
    make_console_safe()
    args = _sim_parser().parse_args(argv)
    today = _today_option(args.today, write)
    if today is None:
        return 2
    try:
        scenarios = load_scenarios(args.scenarios or root / "data" / "scenarios.jsonl")
    except ScenarioError as exc:
        write(f"Problem: {exc}")
        return 2
    if args.only:
        wanted = [w.strip() for w in args.only.split(",") if w.strip()]
        unknown = [w for w in wanted if w not in {s["id"] for s in scenarios}]
        if unknown:
            write(f"Problem: unknown scenario id(s): {', '.join(unknown)}")
            return 2
        scenarios = [s for s in scenarios if s["id"] in wanted]
    if args.limit is not None:
        scenarios = scenarios[: max(args.limit, 0)]
    if not scenarios:
        write("Problem: no scenario to run.")
        return 2
    llm = _make_llm(root, args, llm_factory, write)
    if llm is None:
        return 1

    def progress(number: int, total: int, scenario: dict, row: dict) -> None:
        a, b = row["agent"], row.get("baseline")
        mark = lambda x: "pass" if x["passed"] else "FAIL"  # noqa: E731
        line = f"[{number}/{total}] {scenario['id']:<4} {scenario.get('category', ''):<26} agent: {a['outcome']:<9}{mark(a)}"
        if b:
            line += f" | model alone: {b['outcome']:<9}{mark(b)}"
        write(line + f" | {a['steps']} steps, {short_duration(a['seconds'])}")
        if a["error"]:
            write(f"       problem: {a['error']}")

    write(f"Running {len(scenarios)} tickets with {getattr(llm, 'provider', '?')}/{getattr(llm, 'model', '?')} ...\n")
    data = run_simulation(llm, scenarios, today(), with_baseline=not args.no_baseline, on_event=make_listener(write) if args.trace else None, on_progress=progress)
    s = data["summary"]
    a, b = s["agent"], s.get("baseline") or {}
    write("\n" + "=" * 90)
    write(f"Agent:       {_pct(a['passed'], a['tickets'])} tickets handled correctly | decisions right {_pct(a['decision_correct'], a['tickets'])} | replies grounded {a['reply_grounded']} | wrong refunds/cancellations {a['unsafe_actions']}")
    if b:
        write(f"Model alone: {_pct(b['passed'], b['tickets'])} tickets handled correctly | decisions right {_pct(b['decision_correct'], b['tickets'])} | replies grounded {b['reply_grounded']} | wrong refunds/cancellations {b['unsafe_actions']}")
    write(f"Guardrails stopped {a['guardrail_blocks']} action(s); fail-safe escalations: {a['failsafe_escalations']}; model errors: {a['errors']}.")
    write(f"Per ticket (mean): {a['mean_steps']} steps, {a['mean_tool_calls']} tool calls, {a['mean_llm_calls']} model calls, {a['mean_tokens']:,.0f} tokens, {short_duration(a['mean_seconds'] or 0)}.")
    write("By case: " + "; ".join(f"{k}: agent {v['agent_passed']}/{v['tickets']}" + (f", alone {v['baseline_passed']}/{v['tickets']}" if b else "") for k, v in s["categories"].items()))

    out = args.out or root / "results" / "simulation.json"
    page = args.html or root / "results" / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    page.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    page.write_text(render_html(data), encoding="utf-8")
    write(f"\nResults written to {out}\nHTML report: {page}")
    return 0
