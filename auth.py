"""Local demo authentication. Provision users out of band with auth.py."""
import argparse
import base64
import binascii
import getpass
import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

ROLES = ("clinician", "pharmacist", "duty_manager", "evaluator")
ITERATIONS = 600_000
DUMMY_SALT = bytes(16)

def connection():
    path = os.getenv("MED_GURU_AUTH_DB", "med_guru_auth.db")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, role TEXT NOT NULL, salt BLOB NOT NULL, digest BLOB NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, expires REAL NOT NULL)")
    db.commit()
    return db

def digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)

def provision(username, role, password):
    if role not in ROLES or not username or len(username)>80 or not username.isascii() or not all(c.isalnum() or c in "._-" for c in username):
        raise ValueError("Invalid username or role")
    if len(password)<12 or len(password)>256:
        raise ValueError("Password must contain 12–256 characters")
    salt = secrets.token_bytes(16)
    with closing(connection()) as db, db:
        db.execute("INSERT INTO users VALUES (?,?,?,?) ON CONFLICT(username) DO UPDATE SET role=excluded.role,salt=excluded.salt,digest=excluded.digest",
                   (username,role,salt,digest(password,salt)))
        db.execute("DELETE FROM sessions WHERE username=?", (username,))

def register(username, role, password):
    """Create a new account; never overwrites an existing username. Returns False if taken."""
    if role not in ROLES or not username or len(username)>80 or not username.isascii() or not all(c.isalnum() or c in "._-" for c in username):
        raise ValueError("Invalid username or role")
    if len(password)<12 or len(password)>256:
        raise ValueError("Password must contain 12–256 characters")
    salt = secrets.token_bytes(16)
    with closing(connection()) as db, db:
        cur = db.execute("INSERT OR IGNORE INTO users VALUES (?,?,?,?)", (username,role,salt,digest(password,salt)))
        return cur.rowcount == 1

def login(username,password):
    if len(username)>80 or len(password)>256:
        return None
    with closing(connection()) as db, db:
        row = db.execute("SELECT role,salt,digest FROM users WHERE username=?", (username,)).fetchone()
        candidate = digest(password,row[1] if row else DUMMY_SALT)
        if not row or not hmac.compare_digest(candidate,row[2]):
            return None
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM sessions WHERE expires<=?",(time.time(),))
        db.execute("INSERT INTO sessions VALUES (?,?,?)",(hashlib.sha256(token.encode()).hexdigest(),username,time.time()+8*3600))
        return {"token":token,"username":username,"role":row[0],"expires_in":28800}

def session(token):
    if not token or len(token)>100:
        return None
    with closing(connection()) as db:
        row=db.execute("SELECT u.username,u.role FROM sessions s JOIN users u ON u.username=s.username WHERE s.token_hash=? AND s.expires>?",(hashlib.sha256(token.encode()).hexdigest(),time.time())).fetchone()
    return {"username":row[0],"role":row[1]} if row else None

def revoke(token):
    with closing(connection()) as db, db:
        db.execute("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))

if __name__=="__main__":
    from dotenv import load_dotenv
    load_dotenv()
    parser=argparse.ArgumentParser(description="Create or reset a fictional-demo account")
    parser.add_argument("username")
    parser.add_argument("role",choices=ROLES)
    args=parser.parse_args()
    password=getpass.getpass("Password (12+ characters): ")
    if password!=getpass.getpass("Repeat password: "):
        parser.error("Passwords do not match")
    provision(args.username,args.role,password)
    print("Account provisioned; existing sessions revoked.")
