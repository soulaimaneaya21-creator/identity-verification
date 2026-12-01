from io import BytesIO
from pathlib import Path
import asyncio
import re

import cv2
import httpx
import numpy as np
import pytest
from starlette.datastructures import UploadFile
from starlette.requests import Request

from src.api import auth
import src.api.app as api_module


ROOT = Path(__file__).resolve().parents[1]


def _test_request():
    return Request({
        "type": "http", "method": "POST", "scheme": "http", "server": ("test", 80),
        "path": "/verify", "query_string": b"", "headers": [],
    })


def _upload(image, filename="sample.jpg"):
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return UploadFile(file=BytesIO(encoded.tobytes()), filename=filename)


def test_health_reports_threshold_not_calibrated():
    result = asyncio.run(api_module.health())

    assert result["status"] == "ok"
    assert result["decision_threshold_calibrated"] is False


def test_invalid_upload_is_rejected_without_calling_engine(monkeypatch):
    async def run(*args):
        raise AssertionError("engine should not run")

    monkeypatch.setattr(api_module, "run_in_threadpool", run)
    card = UploadFile(file=BytesIO(b"not an image"), filename="private-name.jpg")
    selfie = UploadFile(file=BytesIO(b"not an image"), filename="selfie.jpg")

    response = asyncio.run(api_module.verify(_test_request(), card, selfie, user={}, identity_session=None))

    assert response.status_code == 400
    assert response.body.find(b"private-name") == -1


@pytest.mark.parametrize(("filename", "payload"), [("empty.jpg", b""), ("document.pdf", b"%PDF-1.7")])
def test_empty_and_pdf_uploads_are_rejected(monkeypatch, filename, payload):
    async def run(*args):
        raise AssertionError("engine should not run")

    monkeypatch.setattr(api_module, "run_in_threadpool", run)
    card = UploadFile(file=BytesIO(payload), filename=filename)
    selfie = _upload(cv2.imread(str(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg")))

    response = asyncio.run(api_module.verify(_test_request(), card, selfie, user={}, identity_session=None))

    assert response.status_code == 400
    assert card.file.closed and selfie.file.closed


def test_valid_upload_uses_engine_and_closes_files(monkeypatch):
    class Outcome:
        @staticmethod
        def to_dict():
            return {"status": "INDETERMINATE", "code": "THRESHOLD_NOT_CALIBRATED"}

    image_arrays = []

    async def fake_threadpool(function, *args):
        assert function is api_module.verify_identity
        assert all(isinstance(image, np.ndarray) for image in args)
        image_arrays.extend(args)
        return Outcome()

    monkeypatch.setattr(api_module, "run_in_threadpool", fake_threadpool)
    image = cv2.imread(str(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"))
    card, selfie = _upload(image), _upload(image)

    result = asyncio.run(api_module.verify(_test_request(), card, selfie, user={}, identity_session=None))

    assert result["status"] == "INDETERMINATE"
    assert card.file.closed and selfie.file.closed
    assert all(not np.any(image) for image in image_arrays)


def test_backend_exception_returns_generic_error_and_clears_buffers(monkeypatch):
    image_arrays = []

    async def fail_after_decode(_function, *args):
        image_arrays.extend(args)
        raise RuntimeError("must not be returned to the caller")

    monkeypatch.setattr(api_module, "run_in_threadpool", fail_after_decode)
    image = cv2.imread(str(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"))
    card, selfie = _upload(image), _upload(image)

    response = asyncio.run(api_module.verify(_test_request(), card, selfie, user={}, identity_session=None))

    assert response.status_code == 500
    assert b"must not be returned" not in response.body
    assert card.file.closed and selfie.file.closed
    assert image_arrays and all(not np.any(buffer) for buffer in image_arrays)


def test_file_size_limit_returns_413(monkeypatch):
    async def no_engine(*args):
        raise AssertionError("engine should not run")

    monkeypatch.setattr(api_module, "run_in_threadpool", no_engine)
    monkeypatch.setattr(api_module, "MAX_IMAGE_BYTES", 3)
    card = UploadFile(file=BytesIO(b"1234"), filename="card.jpg")
    selfie = UploadFile(file=BytesIO(b"123"), filename="selfie.jpg")

    response = asyncio.run(api_module.verify(_test_request(), card, selfie, user={}, identity_session=None))

    assert response.status_code == 413


def test_valid_png_is_decoded():
    from PIL import Image

    png_buffer = BytesIO()
    Image.new("RGB", (32, 24), "white").save(png_buffer, format="PNG")

    decoded = api_module._decode_image(png_buffer.getvalue(), "sample.png")

    assert decoded is not None
    assert decoded.shape == (24, 32, 3)
    decoded.fill(0)


def test_http_routes_work_end_to_end_without_model_loading(monkeypatch, tmp_path):
    class Outcome:
        @staticmethod
        def to_dict():
            return {"status": "INDETERMINATE", "code": "THRESHOLD_NOT_CALIBRATED"}

    monkeypatch.setattr(api_module, "verify_identity", lambda *args: Outcome())
    monkeypatch.setenv("IDENTITY_AUTH_SECRET_KEY", "test-only-secret-key-with-32-characters-minimum")
    monkeypatch.setenv("IDENTITY_AUTH_DB", str(tmp_path / "test-api-users.sqlite3"))
    image = cv2.imread(str(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"))
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    payload = encoded.tobytes()

    async def send_requests():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            registered = await client.post("/auth/register", json={
                "full_name": "Test User", "email": "api-test@example.test", "password": "StrongPassphrase123!"
            })
            login = await client.post("/auth/login", json={
                "email": "api-test@example.test", "password": "StrongPassphrase123!"
            })
            assert registered.status_code == 201
            assert login.status_code == 200
            token = login.json()["access_token"]
            profile = await client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
            result = await client.post(
                "/verify",
                headers={"Authorization": f"Bearer {token}"},
                files={
                    "card": ("card.jpg", payload, "image/jpeg"),
                    "selfie": ("selfie.jpg", payload, "image/jpeg"),
                },
            )
            logout = await client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"})
            revoked_profile = await client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
            return health, result, profile, logout, revoked_profile

    health, result, profile, logout, revoked_profile = asyncio.run(send_requests())

    assert health.status_code == 200
    assert health.json()["decision_threshold_calibrated"] is False
    assert result.status_code == 200
    assert result.json()["status"] == "INDETERMINATE"
    assert profile.json()["email"] == "api-test@example.test"
    assert logout.status_code == 204
    assert revoked_profile.status_code == 401


def test_verify_route_requires_authentication():
    async def send_request():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/verify", files={
                "card": ("card.jpg", b"not-read-without-auth", "image/jpeg"),
                "selfie": ("selfie.jpg", b"not-read-without-auth", "image/jpeg"),
            })

    result = asyncio.run(send_request())
    assert result.status_code == 401


def test_browser_session_survives_new_client_and_logout_revokes_it(monkeypatch, tmp_path):
    monkeypatch.setenv("IDENTITY_AUTH_SECRET_KEY", "browser-test-secret-key-with-enough-length-123456")
    monkeypatch.setenv("IDENTITY_AUTH_DB", str(tmp_path / "browser-users.sqlite3"))

    async def exercise_browser_session():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as browser:
            await browser.post("/auth/register", json={
                "full_name": "Browser Test", "email": "browser@example.test", "password": "BrowserPassphrase123!"
            })
            login_page = await browser.get("/auth/login/browser")
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', login_page.text).group(1)
            second_login_page = await browser.get("/auth/login/browser")
            second_csrf = re.search(r'name="csrf_token" value="([^"]+)"', second_login_page.text).group(1)
            logged_in = await browser.post(
                "/auth/login/browser",
                data={"email": "browser@example.test", "password": "BrowserPassphrase123!", "csrf_token": csrf},
                headers={"Origin": "http://test"},
            )
            return_to_app = await browser.get("/auth/me")
            token = browser.cookies.get("identity_session")
            profile_after_reload = None
            async with httpx.AsyncClient(transport=transport, base_url="http://test", cookies={"identity_session": token}) as reloaded_browser:
                profile_after_reload = await reloaded_browser.get("/auth/me")
            confirmation = await browser.get("/auth/logout/browser")
            logged_out = await browser.post(
                "/auth/logout/browser", headers={"Origin": "http://test"}
            )
            blocked_after_logout = await browser.get("/auth/me")
            return login_page, csrf, second_csrf, logged_in, return_to_app, profile_after_reload, confirmation, logged_out, blocked_after_logout

    page, csrf, second_csrf, login, profile, profile_after_reload, confirmation, logout, blocked = asyncio.run(exercise_browser_session())
    assert page.status_code == 200
    assert "IDENTITY VERIFICATION" in page.text
    assert "/auth/register/browser" in page.text
    assert "button.setAttribute('aria-disabled','true')" in page.text
    assert csrf
    assert csrf != second_csrf
    assert login.status_code == 303
    assert login.headers["location"].endswith("?login=ok")
    cookie = login.headers["set-cookie"].lower()
    assert "identity_session=" in cookie and "httponly" in cookie and "samesite=lax" in cookie
    assert "max-age=43200" in cookie
    assert profile.status_code == 200
    assert profile_after_reload.status_code == 200
    assert confirmation.status_code == 200
    assert logout.status_code == 303
    assert blocked.status_code == 401


def test_cookie_authenticated_verify_requires_expected_origin(monkeypatch, tmp_path):
    monkeypatch.setenv("IDENTITY_AUTH_SECRET_KEY", "cookie-origin-secret-key-with-enough-length-123456")
    monkeypatch.setenv("IDENTITY_AUTH_DB", str(tmp_path / "origin-users.sqlite3"))
    monkeypatch.setenv("IDENTITY_FRONTEND_URL", "http://127.0.0.1:8501")

    async def exercise_origin_check():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            await client.post("/auth/register", json={
                "full_name": "Origin Test", "email": "origin@example.test", "password": "OriginPassphrase123!"
            })
            token, _ = auth.login("origin@example.test", "OriginPassphrase123!")
            files = {
                "card": ("card.jpg", b"invalid image", "image/jpeg"),
                "selfie": ("selfie.jpg", b"invalid image", "image/jpeg"),
            }
            client.cookies.set("identity_session", token)
            forged_origin = await client.post("/verify", files=files, headers={"Origin": "http://attacker.test"})
            missing_origin = await client.post("/verify", files=files)
            valid_origin = await client.post("/verify", files=files, headers={"Origin": "http://127.0.0.1:8501"})
            return forged_origin, missing_origin, valid_origin

    forged, missing, valid = asyncio.run(exercise_origin_check())
    assert forged.status_code == 403
    assert missing.status_code == 403
    # The expected origin passes CSRF validation and then reaches normal image validation.
    assert valid.status_code == 400


def test_browser_login_rejects_missing_csrf_and_cross_origin(monkeypatch, tmp_path):
    monkeypatch.setenv("IDENTITY_AUTH_SECRET_KEY", "browser-test-secret-key-with-enough-length-123456")
    monkeypatch.setenv("IDENTITY_AUTH_DB", str(tmp_path / "csrf-users.sqlite3"))

    async def send_request():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.get("/auth/login/browser")
            cross_origin = await client.post(
                "/auth/login/browser",
                data={"email": "x@example.test", "password": "Anything123456!", "csrf_token": "forged"},
                headers={"Origin": "http://attacker.test"},
            )
            stale_form = await client.post(
                "/auth/login/browser",
                data={"email": "x@example.test", "password": "Anything123456!", "csrf_token": "forged"},
                headers={"Origin": "http://test"},
            )
            fresh_csrf = re.search(r'name="csrf_token" value="([^"]+)"', stale_form.text).group(1)
            retry = await client.post(
                "/auth/login/browser",
                data={"email": "x@example.test", "password": "Anything123456!", "csrf_token": fresh_csrf},
                headers={"Origin": "http://test"},
            )
            return cross_origin, stale_form, retry

    cross_origin, stale_form, retry = asyncio.run(send_request())
    assert cross_origin.status_code == 403
    assert stale_form.status_code == 403
    assert "Rechargez la page" in stale_form.text
    assert retry.status_code == 401
    assert "Adresse e-mail ou mot de passe incorrect" in retry.text


def test_browser_registration_authenticates_and_redirects(monkeypatch, tmp_path):
    monkeypatch.setenv("IDENTITY_AUTH_SECRET_KEY", "registration-test-secret-key-with-32-characters")
    monkeypatch.setenv("IDENTITY_AUTH_DB", str(tmp_path / "browser-registration.sqlite3"))

    async def exercise_registration():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as browser:
            page = await browser.get("/auth/register/browser")
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
            second_page = await browser.get("/auth/register/browser")
            second_csrf = re.search(r'name="csrf_token" value="([^"]+)"', second_page.text).group(1)
            registered = await browser.post(
                "/auth/register/browser",
                data={
                    "full_name": "New Browser User",
                    "email": "new-browser@example.test",
                    "password": "BrowserPassphrase123!",
                    "confirm_password": "BrowserPassphrase123!",
                    "csrf_token": csrf,
                },
                headers={"Origin": "http://test"},
            )
            profile_after_registration = await browser.get("/auth/me")
            duplicate_page = await browser.get("/auth/register/browser")
            duplicate_csrf = re.search(r'name="csrf_token" value="([^"]+)"', duplicate_page.text).group(1)
            duplicate = await browser.post(
                "/auth/register/browser",
                data={
                    "full_name": "New Browser User",
                    "email": "new-browser@example.test",
                    "password": "BrowserPassphrase123!",
                    "confirm_password": "BrowserPassphrase123!",
                    "csrf_token": duplicate_csrf,
                },
                headers={"Origin": "http://test"},
            )
            logout_page = await browser.get("/auth/logout/browser")
            logout = await browser.post("/auth/logout/browser", headers={"Origin": "http://test"})
            profile_after_logout = await browser.get("/auth/me")
            login_page = await browser.get("/auth/login/browser")
            login_csrf = re.search(r'name="csrf_token" value="([^"]+)"', login_page.text).group(1)
            bad_login = await browser.post(
                "/auth/login/browser",
                data={"email": "new-browser@example.test", "password": "incorrect-password", "csrf_token": login_csrf},
                headers={"Origin": "http://test"},
            )
            login = await browser.post(
                "/auth/login/browser",
                data={"email": "new-browser@example.test", "password": "BrowserPassphrase123!", "csrf_token": login_csrf},
                headers={"Origin": "http://test"},
            )
            profile_after_login = await browser.get("/auth/me")
            return (
                page, csrf, second_csrf, registered, profile_after_registration, duplicate,
                logout_page, logout, profile_after_logout, bad_login, login, profile_after_login,
            )

    (
        page, csrf, second_csrf, registered, profile_after_registration, duplicate,
        logout_page, logout, profile_after_logout, bad_login, login, profile_after_login,
    ) = asyncio.run(exercise_registration())
    assert page.status_code == 200
    assert "button.setAttribute('aria-disabled','true')" in page.text
    assert "Création du compte…" in page.text
    assert csrf != second_csrf
    assert registered.status_code == 303
    assert registered.headers["location"].endswith("?login=ok")
    assert "identity_session=" in registered.headers["set-cookie"]
    assert "httponly" in registered.headers["set-cookie"].lower()
    assert profile_after_registration.status_code == 200
    assert profile_after_registration.json()["email"] == "new-browser@example.test"
    assert duplicate.status_code == 409
    assert "existe déjà" in duplicate.text
    assert logout_page.status_code == 200
    assert logout.status_code == 303
    assert profile_after_logout.status_code == 401
    assert bad_login.status_code == 401
    assert "Adresse e-mail ou mot de passe incorrect" in bad_login.text
    assert login.status_code == 303
    assert login.headers["location"].endswith("?login=ok")
    assert profile_after_login.status_code == 200


def test_oversized_decoded_image_is_rejected(monkeypatch):
    from io import BytesIO
    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (20, 20), "white").save(image_buffer, format="PNG")
    monkeypatch.setattr(api_module, "MAX_IMAGE_PIXELS", 300)
    assert api_module._decode_image(image_buffer.getvalue(), "large.png") is None
    assert api_module._decode_image(image_buffer.getvalue(), "wrong.webp") is None
