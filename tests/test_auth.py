import pytest

from src.api import auth


def _configure_auth(monkeypatch, tmp_path):
    monkeypatch.setenv("IDENTITY_AUTH_DB", str(tmp_path / "users.sqlite3"))
    monkeypatch.setenv("IDENTITY_AUTH_SECRET_KEY", "test-secret-key-that-is-long-enough-for-tests")


def test_passwords_are_scrypt_hashed_and_session_can_be_revoked(monkeypatch, tmp_path):
    _configure_auth(monkeypatch, tmp_path)
    user = auth.register("  Example   User ", "Person@Example.com", "LongPassphrase123!")
    assert user["full_name"] == "Example User"
    assert user["email"] == "person@example.com"

    with auth._connection() as connection:
        row = connection.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()
    assert row["password_hash"].startswith("scrypt$")
    assert "LongPassphrase123!" not in row["password_hash"]

    token, logged_in_user = auth.login("PERSON@example.com", "LongPassphrase123!")
    assert logged_in_user["id"] == user["id"]
    assert auth.authenticate(token)["email"] == user["email"]
    auth.logout(token)
    with pytest.raises(auth.AuthError, match="Session invalide"):
        auth.authenticate(token)


def test_registration_validates_email_password_and_uniqueness(monkeypatch, tmp_path):
    _configure_auth(monkeypatch, tmp_path)
    with pytest.raises(auth.AuthError, match="adresse e-mail"):
        auth.register("Example User", "invalid", "LongPassphrase123!")
    with pytest.raises(auth.AuthError, match="12 et 128"):
        auth.register("Example User", "user@example.com", "short")

    auth.register("Example User", "user@example.com", "LongPassphrase123!")
    with pytest.raises(auth.AuthError, match="existe déjà"):
        auth.register("Another User", "USER@example.com", "DifferentPassphrase123!")


def test_login_rejects_wrong_password(monkeypatch, tmp_path):
    _configure_auth(monkeypatch, tmp_path)
    auth.register("Example User", "user@example.com", "LongPassphrase123!")
    with pytest.raises(auth.AuthError, match="incorrect"):
        auth.login("user@example.com", "WrongPassphrase123!")


def test_expired_session_is_rejected(monkeypatch, tmp_path):
    _configure_auth(monkeypatch, tmp_path)
    auth.register("Example User", "user@example.com", "LongPassphrase123!")
    token, _ = auth.login("user@example.com", "LongPassphrase123!")
    with auth._connection() as connection:
        connection.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00+00:00'")

    with pytest.raises(auth.AuthError, match="Session invalide"):
        auth.authenticate(token)
