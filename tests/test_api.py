import asyncio
from io import BytesIO
from pathlib import Path
import asyncio

import cv2
import httpx
import numpy as np
from starlette.datastructures import UploadFile

import src.api.app as api_module


ROOT = Path(__file__).resolve().parents[1]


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

    response = asyncio.run(api_module.verify(card, selfie))

    assert response.status_code == 400
    assert response.body.find(b"private-name") == -1


def test_valid_upload_uses_engine_and_closes_files(monkeypatch):
    class Outcome:
        @staticmethod
        def to_dict():
            return {"status": "INDETERMINATE", "code": "THRESHOLD_NOT_CALIBRATED"}

    async def fake_threadpool(function, *args):
        assert function is api_module.verify_identity
        assert all(isinstance(image, np.ndarray) for image in args)
        return Outcome()

    monkeypatch.setattr(api_module, "run_in_threadpool", fake_threadpool)
    image = cv2.imread(str(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"))
    card, selfie = _upload(image), _upload(image)

    result = asyncio.run(api_module.verify(card, selfie))

    assert result["status"] == "INDETERMINATE"
    assert card.file.closed and selfie.file.closed


def test_file_size_limit_returns_413(monkeypatch):
    async def no_engine(*args):
        raise AssertionError("engine should not run")

    monkeypatch.setattr(api_module, "run_in_threadpool", no_engine)
    monkeypatch.setattr(api_module, "MAX_IMAGE_BYTES", 3)
    card = UploadFile(file=BytesIO(b"1234"), filename="card.jpg")
    selfie = UploadFile(file=BytesIO(b"123"), filename="selfie.jpg")

    response = asyncio.run(api_module.verify(card, selfie))

    assert response.status_code == 413


def test_http_routes_work_end_to_end_without_model_loading(monkeypatch):
    class Outcome:
        @staticmethod
        def to_dict():
            return {"status": "INDETERMINATE", "code": "THRESHOLD_NOT_CALIBRATED"}

    monkeypatch.setattr(api_module, "verify_identity", lambda *args: Outcome())
    image = cv2.imread(str(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"))
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    payload = encoded.tobytes()

    async def send_requests():
        transport = httpx.ASGITransport(app=api_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            result = await client.post(
                "/verify",
                files={
                    "card": ("card.jpg", payload, "image/jpeg"),
                    "selfie": ("selfie.jpg", payload, "image/jpeg"),
                },
            )
            return health, result

    health, result = asyncio.run(send_requests())

    assert health.status_code == 200
    assert health.json()["decision_threshold_calibrated"] is False
    assert result.status_code == 200
    assert result.json()["status"] == "INDETERMINATE"
