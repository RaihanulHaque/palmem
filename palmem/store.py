"""The SQLite file that holds the memory: messages, facts, dream diary, settings and daily usage.

One file, no server. Pass ":memory:" as the path to try it without saving anything."""
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

# Keys and tokens with a known shape. Never kept, even when someone pastes one by mistake. Passwords have no shape, so
# they are not found.
SECRETS = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)|"
                     r"\b(?:sk-[\w-]{20,}|AIza[\w-]{30,}|gh[a-z]_\w{30,}|github_pat_\w{30,}|xox[a-z]-[\w-]{20,}|xapp-[\w-]{20,}|"
                     r"A[KS]IA[A-Z0-9]{16}|[rs]k_(?:live|test)_\w{16,}|whsec_[\w+/=]{20,}|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{30,}|"
                     r"pypi-[\w-]{50,}|glpat-[\w-]{20,}|GOCSPX-[\w-]{20,}|ya29\.[\w-]{20,}|SG\.[\w-]{16,}\.[\w-]{16,}|"
                     r"nvapi-[\w-]{20,}|pylf_\w{20,}|\d{8,10}:AA[\w-]{30,}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,})", re.S)

SCHEMA = """
    CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, role TEXT, content TEXT, private INTEGER, at REAL);
    CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, fact TEXT, private INTEGER);
    CREATE TABLE IF NOT EXISTS dreams (id INTEGER PRIMARY KEY, at REAL, text TEXT, private INTEGER);
    CREATE TABLE IF NOT EXISTS talk (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, who TEXT, text TEXT, word TEXT);
    CREATE TABLE IF NOT EXISTS usage (name TEXT, day TEXT, amount REAL, PRIMARY KEY (name, day));
"""


def hide_secrets(text):
    return SECRETS.sub("(secret removed)", text)


class Store:
    def __init__(self, path=":memory:", tz=timezone.utc):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tz, self.path = tz, path
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA secure_delete=ON")  # What is forgotten is overwritten in the file. Not every build does it.
        self.db.executescript(SCHEMA)

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, str(value)))

    def now(self):
        return datetime.now(self.tz)

    def add_message(self, role, content, private=False):
        """Keeps one chat message, so that it can be searched later. Secrets are removed first."""
        return self.db.execute("INSERT INTO messages (role, content, private, at) VALUES (?,?,?,?)",
                               (role, hide_secrets(content), int(private), time.time())).lastrowid

    # Usage per day, in the store's time zone. Used for spending limits.
    def _day(self):
        return datetime.now(self.tz).date().isoformat()

    def used(self, name):
        row = self.db.execute("SELECT amount FROM usage WHERE name=? AND day=?", (name, self._day())).fetchone()
        return row[0] if row else 0

    def use(self, name, amount=1):
        self.db.execute("INSERT INTO usage VALUES (?,?,?) ON CONFLICT(name, day) DO UPDATE "
                        "SET amount=amount+excluded.amount", (name, self._day(), amount))
