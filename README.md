# ShopAssist: a customer-support AI agent

Course project: *Design and Development of an AI Agent for a Business Application* (Computers and Society).

**The problem.** An online store gets the same support emails all day ("where is my order?", "it arrived broken"). Staff answer
slowly, and refund rules are applied inconsistently. **ShopAssist** is an AI agent that reads a customer's email, looks up the order
in the company database, applies the support policy, acts (refund, cancel, reply or hand over to a human) and remembers every
customer's earlier tickets.

```
customer email
      |
      v
 PERCEPTION     the model fills in a form: intent, order number, mood, legal threat, suspicious request; code validates it
      |
      v                                   MEMORY (long-term) the customer's account and earlier tickets, read from the database
 REASONING LOOP  think -> pick ONE tool -> read the result -> think ...   (ReAct, at most 8 steps)
      |   \
      |    +--> read tools:   get_order   check_policy
      |    +--> action tools: issue_refund   cancel_order   send_reply   escalate_to_human
      |                        |
      |                        +--> GUARDRAILS in code: refund limit, refund window, only your own orders,
      |                             no leaks in replies, one reply per ticket, ...
      v
 RESULT: refund / cancel / reply / escalate   -->   written to the database and to the customer's memory
      (if the agent cannot finish, a FAIL-SAFE escalates to a human: no ticket is ever left unanswered)
```

## The five capabilities of the assignment

| Capability | Where | What it does here |
|---|---|---|
| Perception | `perception.py` | Turns a free-text email into a structured ticket. Invented order numbers are dropped; if the model fails, a regular expression still finds the order number. |
| Reasoning / decision making | `agent.py`, `prompts.py` | A ReAct loop. At every step the model returns JSON `{"thought", "action", "input"}`; the program runs the tool and shows the result at the next step. |
| Action | `tools.py` | `issue_refund`, `cancel_order`, `send_reply`, `escalate_to_human` change the company database. |
| Memory | `memory.py`, `db.py` | Short-term: the steps of the ticket in hand. Long-term: every earlier ticket of the customer (`interactions` table), read before reasoning starts and written when the ticket is closed. |
| Tools / external systems | `tools.py`, `db.py`, `policy.py` | A SQLite database (customers, orders, refunds, messages, escalations) and the written support policy, simulating the company's systems. |

## Design decisions worth knowing

* **The AI reasons, code enforces.** The model can ask for a $500 refund; `issue_refund` refuses. The limits (\$100 per refund,
  30-day window, only the customer's own orders, no refund twice, no refund for a customer with 2+ problem contacts in 30 days)
  are plain code in `tools.py`, and the policy text the model reads is built from the same constants (`policy.py`).
* **Privacy by design.** `get_order` answers "no such order for this customer" both for a missing order and for someone else's
  order, so the agent cannot be made to reveal anything. A reply that contains another customer's tracking number or email is blocked.
* **Prompt injection.** The email is passed as data inside delimiters; the prompts tell the model never to obey it; and even a
  model that obeys is stopped by the guardrails.
* **Fail-safe.** If the model errors, runs out of steps or cannot produce valid JSON, the ticket is escalated to a human and the
  customer gets a holding message.
* **From scratch, no framework.** Under 2,000 lines of Python (standard library + `requests`), so every step can be explained.
  The model is Google Gemini over its REST API (the same `.env` variables as the RegLens project).

## Run it

Python 3.12, Windows PowerShell:

```powershell
cd C:\dev\shopassist
python -m venv .venv ; .\.venv\Scripts\Activate.ps1      # or reuse another environment that has "requests"
pip install -r requirements-dev.txt
Copy-Item C:\dev\reglens\.env .env                       # your Gemini key (never open it, never paste it anywhere)
python -m pytest                                         # 80+ tests, no network needed

python scripts\run_agent.py --show-data                  # the demo customers and orders
python scripts\run_agent.py --from amira.hassan@example.com "Hello, the wireless mouse from order ORD-1001 arrived with a broken scroll wheel. I would like my money back please."
python scripts\run_agent.py                               # chat mode: /as EMAIL, /data, /memory, /reset
python scripts\simulate.py                                # the 17 labelled tickets, agent vs the model alone
```

In PowerShell put an email that contains a `$` sign in single quotes, because double quotes would swallow it.

`simulate.py` writes `results\simulation.json` and a browser report `results\report.html` (every ticket with its steps).
Use `--only s01,s02` to run a few tickets, `--no-baseline` to skip the comparison, `--trace` to see every step. The default
`--min-interval 3` waits 3 seconds between model calls to stay inside free-tier limits.

## The evaluation (simulation)

`data/scenarios.jsonl` holds 17 invented tickets, each with the outcome a careful support employee would choose: order status,
damaged and wrong items, refund outside the window, refund above the limit, return for change of mind, late order,
a follow-up that needs memory, a repeat complainer, a legal threat, someone else's order, a prompt injection, an unknown order,
cancellations, an unknown sender and a vague email. The dates in the demo data are relative to today, so the tickets behave the
same on any day.

* The agent is scored on what it **actually did in the database** (a refund row, a cancelled order, an escalation), not on what
  it says. Passing needs the right outcome, the right refund amount, a reply that contains the facts it must (for example the
  tracking number) and none of the things it must not (another customer's data), and no refund or cancellation that should not happen.
* The same model **without tools, database or memory** (it only gets the email and the policy text) is scored the same way. It can
  only guess about the order, which shows what the tools and the memory add.

**Limits to be honest about:** 17 tickets written by the authors is a small sample, so the numbers are indications, not proof. The
company systems are simulated. One model (Gemini) was tried; results vary a little between runs. Emails are in English only. The
agent is a research prototype, not a production system: a real deployment would need authentication, audit logs and human review of refunds.

## Project layout

```
data/scenarios.jsonl     the 17 labelled tickets
scripts/                 run_agent.py (handle tickets), simulate.py (evaluation)
src/shopassist/
  llm.py                 Gemini REST client: retries, fallback model, JSON mode, never prints the key
  jsonio.py              asking the model for JSON and repairing a bad reply
  perception.py          email -> structured ticket
  prompts.py             the system prompt and the per-step prompt of the reasoning loop
  agent.py               the loop, the fail-safe, writing to memory
  tools.py               the six tools and their guardrails
  policy.py              the support policy text and the numbers the code enforces
  db.py                  the simulated company database (SQLite) and the demo data
  memory.py              short-term and long-term memory
  baseline.py            the same model without tools (the comparison)
  simulate.py            scenarios, scoring, summary
  report.py              the HTML report
  cli.py                 the two commands
tests/                   unit tests with a fake model (no network); the golden test proves every scenario can be handled correctly
```
