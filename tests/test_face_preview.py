import cv2
import numpy as np
import pytest

from src.utils.face_preview import encode_face_preview


def test_face_preview_is_encoded_as_bounded_jpeg_in_memory():
    face = np.full((900, 600, 3), 128, dtype=np.uint8)

    encoded = encode_face_preview(face, max_side=256)
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)

    assert encoded.startswith(b"\xff\xd8")
    assert max(decoded.shape[:2]) <= 256


def test_face_preview_rejects_invalid_image():
    with pytest.raises(ValueError):
        encode_face_preview(np.zeros((20, 20), dtype=np.uint8))
