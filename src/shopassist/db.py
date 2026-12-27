"""The company's systems, simulated with a small SQLite database: customers, orders, refunds, messages, escalations and
the customer interaction history (the agent's long-term memory).

``seed`` fills it with made-up data whose dates are RELATIVE to today ("delivered 5 days ago"), so the demo and the
evaluation behave the same on any day.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (email TEXT PRIMARY KEY, name TEXT NOT NULL, member_since TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY, customer_email TEXT NOT NULL REFERENCES customers(email), items TEXT NOT NULL, total REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processing','shipped','delivered','cancelled')),
    ordered_on TEXT NOT NULL, shipped_on TEXT, eta TEXT, delivered_on TEXT, tracking TEXT, refunded REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS refunds (id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, amount REAL NOT NULL, reason TEXT NOT NULL, issued_on TEXT NOT NULL, ticket_id TEXT);
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, to_email TEXT NOT NULL, body TEXT NOT NULL, sent_on TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS escalations (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, customer_email TEXT NOT NULL, reason TEXT NOT NULL, priority TEXT NOT NULL, created_on TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_email TEXT NOT NULL, ticket_id TEXT, on_date TEXT NOT NULL,
    intent TEXT NOT NULL, order_id TEXT, outcome TEXT NOT NULL, summary TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS interactions_by_customer ON interactions (customer_email, on_date);
"""

# (email, name, years as member)
CUSTOMERS = [
    ("amira.hassan@example.com", "Amira Hassan", 2), ("omar.khalil@example.com", "Omar Khalil", 1), ("sara.nabil@example.com", "Sara Nabil", 3),
    ("youssef.adel@example.com", "Youssef Adel", 1), ("lina.farouk@example.com", "Lina Farouk", 2), ("karim.mostafa@example.com", "Karim Mostafa", 4),
    ("nour.saad@example.com", "Nour Saad", 1), ("hana.ibrahim@example.com", "Hana Ibrahim", 2), ("tarek.samir@example.com", "Tarek Samir", 1),
    ("dina.wael@example.com", "Dina Wael", 1),
]  # fmt: skip

# (id, email, [(item, price)], status, ordered days ago, shipped days ago, eta days from today (negative = past), delivered days ago, tracking)
ORDERS = [
    ("ORD-1001", "amira.hassan@example.com", [("Wireless Mouse", 24.99)], "delivered", 12, 10, -6, 5, "TRK-558100"),
    ("ORD-1002", "omar.khalil@example.com", [("Bluetooth Speaker", 79.00)], "shipped", 5, 3, 2, None, "TRK-558201"),
    ("ORD-1003", "sara.nabil@example.com", [("Laptop Stand", 45.00), ("USB Hub", 30.00)], "delivered", 52, 50, -46, 45, "TRK-558302"),
    ("ORD-1004", "youssef.adel@example.com", [("4K Monitor", 349.00)], "delivered", 9, 7, -4, 3, "TRK-558403"),
    ("ORD-1005", "lina.farouk@example.com", [("Phone Case", 15.00)], "delivered", 12, 10, -9, 8, "TRK-558504"),
    ("ORD-1006", "karim.mostafa@example.com", [("Mechanical Keyboard", 59.00)], "shipped", 20, 14, -9, None, "TRK-558377"),
    ("ORD-1007", "nour.saad@example.com", [("Running Shoes", 62.00)], "delivered", 14, 12, -10, 9, "TRK-558705"),
    ("ORD-1008", "hana.ibrahim@example.com", [("Desk Lamp", 35.00)], "delivered", 9, 8, -7, 6, "TRK-558806"),
    ("ORD-1009", "tarek.samir@example.com", [("HD Webcam", 49.00)], "delivered", 8, 6, -5, 4, "TRK-558907"),
    ("ORD-1010", "dina.wael@example.com", [("Yoga Mat", 29.00)], "processing", 1, None, None, None, None),
]  # fmt: skip

# history that exists before the demo starts: (email, days ago, intent, order, outcome, summary)
HISTORY = [
    ("hana.ibrahim@example.com", 21, "late_delivery", "ORD-0907", "refund", "Parcel ORD-0907 was 9 days late; full refund of $22.00 issued."),
    ("hana.ibrahim@example.com", 9, "damaged_or_wrong_item", "ORD-0950", "refund", "Mug in ORD-0950 arrived cracked; refund of $12.50 issued."),
    ("omar.khalil@example.com", 60, "order_status", "ORD-0801", "reply", "Asked where ORD-0801 was; sent tracking. Delivered fine."),
]  # fmt: skip


class Store:
    """All access to the database. Rows come back as plain dicts."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------------------------------------ seeding

    def is_empty(self) -> bool:
        return self.db.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 0

    def seed(self, today: date) -> None:
        """Replace everything with the demo data (dates relative to ``today``)."""
        with self.db:
            for table in ("interactions", "escalations", "messages", "refunds", "orders", "customers"):
                self.db.execute(f"DELETE FROM {table}")
            for email, name, years in CUSTOMERS:
                self.db.execute("INSERT INTO customers VALUES (?,?,?)", (email, name, (today - timedelta(days=365 * years)).isoformat()))
            for oid, email, items, status, ordered, shipped, eta, delivered, tracking in ORDERS:
                ago = lambda n: (today - timedelta(days=n)).isoformat() if n is not None else None  # noqa: E731
                self.db.execute(
                    "INSERT INTO orders (id, customer_email, items, total, status, ordered_on, shipped_on, eta, delivered_on, tracking) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (oid, email, json.dumps(items), round(sum(p for _, p in items), 2), status, ago(ordered), ago(shipped),
                     (today + timedelta(days=eta)).isoformat() if eta is not None else None, ago(delivered), tracking),
                )  # fmt: skip
            for email, days, intent, order, outcome, summary in HISTORY:
                self.add_interaction(email, None, today - timedelta(days=days), intent, order, outcome, summary)

    # ------------------------------------------------------------------------------------------------ reading

    def _one(self, sql: str, args: tuple = ()) -> dict | None:
        row = self.db.execute(sql, args).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def customer(self, email: str) -> dict | None:
        return self._one("SELECT * FROM customers WHERE email = ?", ((email or "").strip().lower(),))

    def customers(self) -> list[dict]:
        return self._all("SELECT * FROM customers ORDER BY email")

    def order(self, order_id: str) -> dict | None:
        row = self._one("SELECT * FROM orders WHERE id = ?", ((order_id or "").strip().upper(),))
        if row:
            row["items"] = [tuple(i) for i in json.loads(row["items"])]
        return row

    def orders_of(self, email: str) -> list[dict]:
        rows = self._all("SELECT * FROM orders WHERE customer_email = ? ORDER BY ordered_on DESC", ((email or "").strip().lower(),))
        for row in rows:
            row["items"] = [tuple(i) for i in json.loads(row["items"])]
        return rows

    def refunds(self, order_id: str | None = None) -> list[dict]:
        if order_id:
            return self._all("SELECT * FROM refunds WHERE order_id = ? ORDER BY id", (order_id,))
        return self._all("SELECT * FROM refunds ORDER BY id")

    def messages(self, ticket_id: str | None = None) -> list[dict]:
        if ticket_id:
            return self._all("SELECT * FROM messages WHERE ticket_id = ? ORDER BY id", (ticket_id,))
        return self._all("SELECT * FROM messages ORDER BY id")

    def escalations(self, ticket_id: str | None = None) -> list[dict]:
        if ticket_id:
            return self._all("SELECT * FROM escalations WHERE ticket_id = ? ORDER BY id", (ticket_id,))
        return self._all("SELECT * FROM escalations ORDER BY id")

    def interactions(self, email: str, since: date | None = None, limit: int = 20) -> list[dict]:
        sql, args = "SELECT * FROM interactions WHERE customer_email = ?", [(email or "").strip().lower()]
        if since:
            sql, args = sql + " AND on_date >= ?", args + [since.isoformat()]
        return self._all(sql + " ORDER BY on_date DESC, id DESC LIMIT ?", tuple(args + [limit]))

    # ------------------------------------------------------------------------------------------------ writing

    def add_refund(self, order_id: str, amount: float, reason: str, today: date, ticket_id: str | None) -> int:
        with self.db:
            cursor = self.db.execute("INSERT INTO refunds (order_id, amount, reason, issued_on, ticket_id) VALUES (?,?,?,?,?)", (order_id, amount, reason, today.isoformat(), ticket_id))
            self.db.execute("UPDATE orders SET refunded = ROUND(refunded + ?, 2) WHERE id = ?", (amount, order_id))
        return int(cursor.lastrowid)

    def cancel_order(self, order_id: str) -> None:
        with self.db:
            self.db.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (order_id,))

    def add_message(self, ticket_id: str | None, to_email: str, body: str, today: date) -> int:
        with self.db:
            return int(self.db.execute("INSERT INTO messages (ticket_id, to_email, body, sent_on) VALUES (?,?,?,?)", (ticket_id, to_email, body, today.isoformat())).lastrowid)

    def add_escalation(self, ticket_id: str | None, email: str, reason: str, priority: str, today: date) -> int:
        with self.db:
            return int(self.db.execute("INSERT INTO escalations (ticket_id, customer_email, reason, priority, created_on) VALUES (?,?,?,?,?)", (ticket_id, email, reason, priority, today.isoformat())).lastrowid)

    def add_interaction(self, email: str, ticket_id: str | None, on_date: date, intent: str, order_id: str | None, outcome: str, summary: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO interactions (customer_email, ticket_id, on_date, intent, order_id, outcome, summary) VALUES (?,?,?,?,?,?,?)",
                ((email or "").strip().lower(), ticket_id, on_date.isoformat(), intent, order_id, outcome, summary[:300]),
            )
