"""Local FastAPI wrapper for the experimental identity-verification engine."""

from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.verification.verification_engine import verify_identity


MAX_IMAGE_BYTES = 10 * 1024 * 1024
app = FastAPI(
    title="Identity Verification: ID Cards and Selfies",
    description="Prototype local de comparaison faciale 1:1; les résultats restent indéterminés tant que le seuil n'est pas calibré.",
    version="0.1.0",
)


def _decode_image(data: bytes) -> Optional[np.ndarray]:
    if not data:
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": "SFace",
        "decision_threshold_calibrated": False,
        "processing": "local",
    }


@app.post("/verify")
async def verify(card: UploadFile = File(...), selfie: UploadFile = File(...)):
    """Compare a card image and selfie in memory; no source file is persisted."""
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

    card_image = _decode_image(card_bytes)
    selfie_image = _decode_image(selfie_bytes)
    if card_image is None or selfie_image is None:
        return JSONResponse(
            status_code=400,
            content={"status": "ERROR", "code": "INVALID_IMAGE", "reason": "Un fichier ne peut pas être décodé comme image."},
        )

    try:
        outcome = await run_in_threadpool(verify_identity, card_image, selfie_image)
        return outcome.to_dict()
    except Exception:
        # Keep filenames, payloads, and stack traces out of responses/logs.
        return JSONResponse(
            status_code=500,
            content={"status": "ERROR", "code": "INTERNAL_ERROR", "reason": "Une erreur technique est survenue pendant le traitement local."},
        )
