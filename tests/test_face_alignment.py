import numpy as np
import pytest

from src.recognition.face_alignment import align_face


TEMPLATE = np.array(
    [[38, 44], [74, 44], [56, 62], [42, 82], [70, 82]],
    dtype=np.float32,
)


def test_align_face_returns_requested_bgr_canvas():
    image = np.full((112, 112, 3), 127, dtype=np.uint8)

    aligned = align_face(image, TEMPLATE, output_size=(112, 112))

    assert aligned.shape == (112, 112, 3)
    assert aligned.dtype == np.uint8


def test_alignment_supports_non_square_output_size():
    image = np.full((240, 240, 3), 127, dtype=np.uint8)
    landmarks = TEMPLATE * 2 + np.array([10, 20], dtype=np.float32)

    aligned = align_face(image, landmarks, output_size=(160, 192))

    assert aligned.shape == (192, 160, 3)


@pytest.mark.parametrize(
    "landmarks",
    [np.zeros((4, 2)), np.full((5, 2), np.nan)],
)
def test_invalid_landmarks_are_rejected(landmarks):
    image = np.zeros((112, 112, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        align_face(image, landmarks)
