"""Small SQLite-backed account and bearer-session service for the local prototype."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSION_SECONDS = 12 * 60 * 60
SESSION_COOKIE_NAME = "identity_session"
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class AuthError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _database_path() -> Path:
    path = Path(os.getenv("IDENTITY_AUTH_DB", str(PROJECT_ROOT / "data" / "identity_users.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(_database_path(), timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL
            );
            """
        )
        yield connection
        connection.commit()
    finally:
        connection.close()


def _password_hash(password: str, *, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    result = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=64)
    return f"scrypt${salt.hex()}${result.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, salt_hex, expected_hex = encoded.split("$", 2)
        if algorithm != "scrypt":
            return False
        actual = _password_hash(password, salt=bytes.fromhex(salt_hex)).split("$", 2)[2]
        return hmac.compare_digest(actual, expected_hex)
    except (ValueError, TypeError):
        return False


def _serializer() -> URLSafeTimedSerializer:
    secret = os.getenv("IDENTITY_AUTH_SECRET_KEY", "")
    if len(secret) < 32:
        raise AuthError("Configurez IDENTITY_AUTH_SECRET_KEY avec au moins 32 caractères.", 503)
    return URLSafeTimedSerializer(secret, salt="identity-verification-session-v1")


def register(full_name: str, email: str, password: str) -> dict:
    full_name = " ".join(full_name.split())
    email = email.strip().lower()
    if not 2 <= len(full_name) <= 100:
        raise AuthError("Le nom complet doit contenir entre 2 et 100 caractères.")
    if len(email) > 254 or not EMAIL_RE.fullmatch(email):
        raise AuthError("Saisissez une adresse e-mail valide.")
    if len(password) < 12 or len(password) > 128:
        raise AuthError("Le mot de passe doit contenir entre 12 et 128 caractères.")
    now = datetime.now(timezone.utc).isoformat()
    user_id = secrets.token_urlsafe(18)
    try:
        with _connection() as connection:
            connection.execute(
                "INSERT INTO users(id, full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, full_name, email, _password_hash(password), now),
            )
    except sqlite3.IntegrityError as exc:
        raise AuthError("Un compte existe déjà pour cette adresse e-mail.", 409) from exc
    return {"id": user_id, "full_name": full_name, "email": email}


def login(email: str, password: str) -> tuple[str, dict]:
    serializer = _serializer()
    email = email.strip().lower()
    with _connection() as connection:
        connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (datetime.now(timezone.utc).isoformat(),))
        user = connection.execute(
            "SELECT id, full_name, email, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
        if user is None or not _verify_password(password, user["password_hash"]):
            raise AuthError("Adresse e-mail ou mot de passe incorrect.", 401)
        token_id = secrets.token_urlsafe(24)
        expires = datetime.now(timezone.utc) + timedelta(seconds=SESSION_SECONDS)
        connection.execute(
            "INSERT INTO sessions(token_id, user_id, expires_at) VALUES (?, ?, ?)",
            (token_id, user["id"], expires.isoformat()),
        )
    token = serializer.dumps({"sub": user["id"], "jti": token_id})
    return token, {"id": user["id"], "full_name": user["full_name"], "email": user["email"]}


def authenticate(token: str) -> dict:
    try:
        payload = _serializer().loads(token, max_age=SESSION_SECONDS)
    except SignatureExpired as exc:
        raise AuthError("La session a expiré. Connectez-vous à nouveau.", 401) from exc
    except BadSignature as exc:
        raise AuthError("Session invalide. Connectez-vous à nouveau.", 401) from exc
    with _connection() as connection:
        row = connection.execute(
            """SELECT users.id, users.full_name, users.email
               FROM sessions JOIN users ON users.id = sessions.user_id
               WHERE sessions.token_id = ? AND sessions.user_id = ? AND sessions.expires_at > ?""",
            (payload.get("jti"), payload.get("sub"), datetime.now(timezone.utc).isoformat()),
        ).fetchone()
    if row is None:
        raise AuthError("Session invalide ou déconnectée.", 401)
    return dict(row)


def logout(token: str) -> None:
    try:
        payload = _serializer().loads(token, max_age=SESSION_SECONDS)
    except (BadSignature, SignatureExpired) as exc:
        raise AuthError("Session invalide.", 401) from exc
    with _connection() as connection:
        connection.execute("DELETE FROM sessions WHERE token_id = ?", (payload.get("jti"),))
