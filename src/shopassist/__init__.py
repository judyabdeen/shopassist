"""ShopAssist: a customer-support AI agent for an online store.

    customer email -> perceive -> (think -> act -> observe) x n -> reply / refund / cancel / escalate -> remember

* perception  ``perception``  the email becomes a structured ticket (intent, order id, mood, legal threat)
* reasoning   ``agent``        a ReAct loop: at each step the model writes a thought and picks ONE tool
* action      ``tools``        issue_refund, cancel_order, send_reply, escalate_to_human (they change the database)
* memory      ``memory``       short-term: the steps of this ticket; long-term: every earlier ticket of the customer
* tools       ``tools``        get_order, check_policy (the company's systems)
* guardrails  ``tools``        the rules that must never depend on the AI: limits, windows, ownership, fail-safe
"""

__version__ = "1.0.0"
