"""In-memory encoding for the minimum face crops shown in the UI and PDF."""

import cv2
import numpy as np


def encode_face_preview(image: np.ndarray, max_side: int = 512) -> bytes:
    """Encode a BGR face crop as bounded JPEG bytes without writing a file."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("L'aperçu doit être une image BGR uint8 à trois canaux.")
    if max_side < 32:
        raise ValueError("max_side doit être au moins égal à 32 pixels.")

    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not success:
        raise ValueError("Impossible d'encoder l'aperçu du visage.")
    return encoded.tobytes()
