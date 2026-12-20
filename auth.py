"""Tiny SQLite auth + activity log (salted PBKDF2 password hashes)."""
import hashlib, os, re, secrets, sqlite3
import pandas as pd

DB = "data/app.db"


def _conn():
    os.makedirs("data", exist_ok=True)
    return sqlite3.connect(DB)


def _hash(pw, salt_hex):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt_hex), 120_000).hex()


def init():
    with _conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, pw_hash TEXT, salt TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("CREATE TABLE IF NOT EXISTS uploads(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, name TEXT, rows INTEGER, users INTEGER, ts TEXT DEFAULT CURRENT_TIMESTAMP)")
    register("demo", "demo123")  # demo account for presentations (ignored if it exists)


def register(username, pw):
    if not re.fullmatch(r"[A-Za-z0-9_]{3,20}", username or ""):
        return False, "Username must be 3-20 letters, digits or underscore."
    if len(pw or "") < 6:
        return False, "Password must be at least 6 characters."
    salt = secrets.token_hex(16)
    try:
        with _conn() as c:
            c.execute("INSERT INTO users(username, pw_hash, salt) VALUES (?,?,?)", (username, _hash(pw, salt), salt))
        return True, "Account created. You can log in now."
    except sqlite3.IntegrityError:
        return False, "That username is already taken."


def login(username, pw):
    with _conn() as c:
        row = c.execute("SELECT pw_hash, salt FROM users WHERE username=?", (username,)).fetchone()
    return bool(row) and secrets.compare_digest(row[0], _hash(pw, row[1]))


def log_upload(username, name, rows, n_users):
    with _conn() as c:
        c.execute("INSERT INTO uploads(username, name, rows, users) VALUES (?,?,?,?)", (username, name, rows, n_users))


def history(username):
    with _conn() as c:
        return pd.read_sql_query("SELECT ts AS time, name AS dataset, rows AS transactions, users FROM uploads WHERE username=? ORDER BY id DESC LIMIT 20", c, params=(username,))
