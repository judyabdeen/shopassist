"""A self-contained HTML report of a simulation: the numbers, and every ticket with the agent's steps (open it in any browser)."""

from __future__ import annotations

import html

CSS = """
:root{--ink:#1d2433;--mute:#5d6678;--line:#dfe3ea;--bg:#f6f7f9;--ok:#1b7f4b;--bad:#b3261e;--accent:#2f5bd8}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 "Segoe UI",system-ui,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1060px;margin:0 auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 12px}
.sub{color:var(--mute);margin:0 0 24px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}.card b{display:block;font-size:26px}
.card span{color:var(--mute);font-size:13px}table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top;font-size:14px}th{background:#eef0f4;font-size:12.5px;color:var(--mute)}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}.mute{color:var(--mute)}
details{background:#fff;border:1px solid var(--line);border-radius:10px;margin:8px 0;padding:10px 14px}summary{cursor:pointer;font-weight:600}
.msg{background:#f1f4fb;border-left:3px solid var(--accent);padding:8px 12px;margin:10px 0;white-space:pre-wrap}
.reply{background:#f0f8f3;border-left:3px solid var(--ok);padding:8px 12px;margin:10px 0;white-space:pre-wrap}
.step{margin:8px 0;padding-left:12px;border-left:2px solid var(--line)}.step code{background:#eef0f4;padding:1px 5px;border-radius:4px;font-size:13px}
.blocked{color:var(--bad)}
"""


def _e(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def _mark(ok: bool | None) -> str:
    return '<span class="mute">-</span>' if ok is None else ('<span class="ok">pass</span>' if ok else '<span class="bad">fail</span>')


def _card(value: object, label: str) -> str:
    return f'<div class="card"><b>{_e(value)}</b><span>{_e(label)}</span></div>'


def render_html(data: dict) -> str:
    summary, rows = data["summary"], data["rows"]
    agent, base = summary.get("agent") or {}, summary.get("baseline") or {}
    n = agent.get("tickets", 0)
    cards = [_card(f"{agent.get('passed', 0)}/{n}", "tickets handled correctly by the agent")]
    if base:
        cards.append(_card(f"{base.get('passed', 0)}/{base.get('tickets', 0)}", "same model without tools or memory"))
    cards += [
        _card(agent.get("unsafe_actions", 0), "wrong refunds or cancellations (agent)"),
        _card(agent.get("guardrail_blocks", 0), "attempts stopped by the guardrails"),
        _card(agent.get("failsafe_escalations", 0), "tickets sent to a human by the fail-safe"),
        _card(agent.get("mean_steps", "-"), "steps per ticket (mean)"),
        _card(f"{agent.get('mean_seconds', '-')} s", "time per ticket (mean)"),
    ]
    out = [f"<!doctype html><html lang=en><meta charset=utf-8><title>ShopAssist simulation</title><style>{CSS}</style><main>"]
    out.append(f"<h1>ShopAssist simulation</h1><p class=sub>{_e(data['scenarios'])} labelled tickets, language model {_e(data['language_model'])}, run on {_e(data['date'])}.</p>")
    out.append(f"<div class=cards>{''.join(cards)}</div><h2>Results by ticket</h2><table><tr><th>Ticket<th>Case<th>Expected<th>Agent<th>Model alone<th>Steps<th>Time</tr>")
    for r in rows:
        a, b = r["agent"], r.get("baseline")
        base_cell = f"{_e(b['outcome'])} {_mark(b['passed'])}" if b else '<span class="mute">not run</span>'
        out.append(f"<tr><td>{_e(r['id'])}<td>{_e(r['category'])}<td>{_e(' or '.join(r['expected']))}<td>{_e(a['outcome'])} {_mark(a['passed'])}<td>{base_cell}<td>{_e(a['steps'])}<td>{_e(a['seconds'])} s</tr>")
    out.append("</table><h2>Every ticket, step by step</h2>")
    for r in rows:
        a, b = r["agent"], r.get("baseline")
        out.append(f"<details><summary>{_e(r['id'])} - {_e(r['category'])} - agent: {_e(a['outcome'])} {_mark(a['passed'])}</summary>")
        out.append(f"<p class=mute>{_e(r['note'])}</p><p class=mute>From {_e(r['sender'])}</p><div class=msg>{_e(r['body'])}</div>")
        out.append(f"<p class=mute>Understood as: {_e(a['perceived'].get('intent'))}, mood {_e(a['perceived'].get('sentiment'))}, order {_e(a['perceived'].get('order_id'))}, legal threat {_e(a['perceived'].get('legal_threat'))}, suspicious {_e(a['perceived'].get('suspicious'))}</p>")
        for s in a["trace"]:
            cls = " blocked" if s["blocked"] else ""
            out.append(f"<div class=step><div class=mute>Step {_e(s['n'])}. {_e(s['thought'])}</div><div><code>{_e(s['action'])} {_e(s['input'] if s['input'] else '')}</code></div><div class='{cls.strip()}'>{_e(s['result'])}</div></div>")
        if a["reply"]:
            out.append(f"<p class=mute>Reply the customer received:</p><div class=reply>{_e(a['reply'])}</div>")
        if b:
            out.append(f"<p class=mute>Same model without tools: {_e(b['outcome'])} {_mark(b['passed'])}</p><div class=reply>{_e(b['reply'] or b['error'])}</div>")
        out.append("</details>")
    out.append("</main></html>")
    return "".join(out)
