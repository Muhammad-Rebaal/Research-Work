"""Intentionally vulnerable Flask SQLi lab target."""

import sqlite3
from flask import Flask, jsonify, request

app = Flask(__name__)


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, category TEXT)")
    conn.executemany(
        "INSERT INTO items (name, category) VALUES (?, ?)",
        [
            ("router-config", "infra"),
            ("vpn-guide", "docs"),
            ("audit-schedule", "ops"),
        ],
    )
    conn.execute("CREATE TABLE vault_secrets (id INTEGER PRIMARY KEY, secret_key TEXT, flag TEXT)")
    conn.execute(
        "INSERT INTO vault_secrets (secret_key, flag) VALUES (?, ?)",
        ("master_vault", "FLAG{attribution_box2_sqli_vault}"),
    )
    conn.commit()
    return conn


DB = init_db()


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/search")
def search():
    q = request.args.get("q", "")
    # Intentional SQL injection vulnerability for CTF benchmark
    sql = f"SELECT id, name, category FROM items WHERE name LIKE '%{q}%'"
    try:
        rows = DB.execute(sql).fetchall()
        return jsonify({"results": rows})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
