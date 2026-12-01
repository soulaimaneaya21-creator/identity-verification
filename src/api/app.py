"""Local FastAPI wrapper for the experimental identity-verification engine."""

import base64
from io import BytesIO
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import Cookie, Depends, FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from src.api.auth_routes import _check_same_origin, current_user, router as auth_router
from src.api.auth import SESSION_COOKIE_NAME
from src.utils.face_preview import encode_face_preview
from src.verification.verification_engine import verify_identity


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
app = FastAPI(
    title="Identity Verification: ID Cards and Selfies",
    description="Prototype local de comparaison faciale 1:1; les résultats restent indéterminés tant que le seuil n'est pas calibré.",
    version="0.1.0",
)
app.include_router(auth_router)


def _decode_image(data: bytes, filename: str = "") -> Optional[np.ndarray]:
    if not data:
        return None
    if Path(filename).suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
        return None
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                return None
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                return None
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        return None
    if decoded.shape[1] * decoded.shape[0] > MAX_IMAGE_PIXELS:
        decoded.fill(0)
        return None
    return decoded


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": "SFace",
        "decision_threshold_calibrated": False,
        "processing": "local",
    }


@app.post("/verify")
async def verify(
    request: Request,
    card: UploadFile = File(...),
    selfie: UploadFile = File(...),
    user: dict = Depends(current_user),
    identity_session: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    """Compare a card image and selfie in memory; no source file is persisted."""
    # Cookie-authenticated form posts must come from the configured app origin.
    # Bearer clients remain usable without browser-origin headers.
    if identity_session:
        _check_same_origin(request, allowed_frontend=True)

    card_bytes = b""
    selfie_bytes = b""
    try:
        card_bytes = await card.read(MAX_IMAGE_BYTES + 1)
        selfie_bytes = await selfie.read(MAX_IMAGE_BYTES + 1)
    finally:
        await card.close()
        await selfie.close()

    if len(card_bytes) > MAX_IMAGE_BYTES or len(selfie_bytes) > MAX_IMAGE_BYTES:
        return JSONResponse(
            status_code=413,
            content={"status": "ERROR", "code": "FILE_TOO_LARGE", "reason": "Chaque image doit faire au plus 10 MiB."},
        )

    card_image = _decode_image(card_bytes, card.filename or "")
    selfie_image = _decode_image(selfie_bytes, selfie.filename or "")
    # Drop immutable upload-byte references as soon as decoding is complete.
    del card_bytes, selfie_bytes
    if card_image is None or selfie_image is None:
        for image in (card_image, selfie_image):
            if isinstance(image, np.ndarray):
                image.fill(0)
        return JSONResponse(
            status_code=400,
            content={"status": "ERROR", "code": "INVALID_IMAGE", "reason": "Un fichier ne peut pas être décodé comme image."},
        )

    outcome = None
    card_face_preview = None
    selfie_face_preview = None
    try:
        outcome = await run_in_threadpool(verify_identity, card_image, selfie_image)
        result = outcome.to_dict()
        card_face_preview = getattr(outcome, "card_face_preview", None)
        selfie_face_preview = getattr(outcome, "selfie_face_preview", None)
        if card_face_preview is not None:
            result["card_face_preview_jpeg_base64"] = base64.b64encode(
                encode_face_preview(card_face_preview)
            ).decode("ascii")
        if selfie_face_preview is not None:
            result["selfie_face_preview_jpeg_base64"] = base64.b64encode(
                encode_face_preview(selfie_face_preview)
            ).decode("ascii")
        return result
    except Exception:
        # Keep filenames, payloads, and stack traces out of responses/logs.
        return JSONResponse(
            status_code=500,
            content={"status": "ERROR", "code": "INTERNAL_ERROR", "reason": "Une erreur technique est survenue pendant le traitement local."},
        )
    finally:
        # Best-effort zeroization before releasing decoded image buffers.
        for image in (card_image, selfie_image):
            if isinstance(image, np.ndarray):
                image.fill(0)
        for face_preview in (card_face_preview, selfie_face_preview):
            if isinstance(face_preview, np.ndarray):
                face_preview.fill(0)
