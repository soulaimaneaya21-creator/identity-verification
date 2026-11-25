from pathlib import Path

import cv2
import numpy as np

import src.detection.selfie_face_extractor as selfie_module
from src.detection.selfie_face_extractor import process_selfie
from src.utils.image_utils import load_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _detection(x=40, y=40, width=120, height=120):
    landmarks = [70, 75, 130, 75, 100, 105, 78, 140, 122, 140]
    return np.array([x, y, width, height, *landmarks, 0.95], dtype=np.float32)


def test_invalid_and_low_resolution_images_are_rejected():
    assert process_selfie(None).status == "invalid_image"
    small = np.zeros((100, 120, 3), dtype=np.uint8)
    assert process_selfie(small).status == "rejected_quality"


def test_blank_image_returns_no_face():
    blank = np.full((240, 240, 3), 127, dtype=np.uint8)

    result = process_selfie(blank)

    assert result.status == "no_face"


def test_multiple_faces_are_rejected():
    image = load_image(PROJECT_ROOT / "data/raw/comparison/document_mobile/normal/normal_02.jpg")

    result = process_selfie(image)

    assert result.status == "multiple_faces"


def test_single_face_can_be_extracted_from_available_sample():
    image = load_image(PROJECT_ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg")

    result = process_selfie(image)

    assert result.status == "ready"
    assert result.face_crop is not None and result.face_crop.size > 0
    assert result.landmarks.shape == (5, 2)
    assert 0.0 <= result.confidence <= 1.0


def test_too_small_face_is_rejected(monkeypatch):
    monkeypatch.setattr(selfie_module, "detect_faces_yunet", lambda *args, **kwargs: [_detection(width=50, height=60)])
    image = np.full((240, 240, 3), 127, dtype=np.uint8)

    result = process_selfie(image)

    assert result.status == "rejected_quality"
    assert "trop petit" in result.reason


def test_dark_and_blurry_images_are_rejected(monkeypatch):
    monkeypatch.setattr(selfie_module, "detect_faces_yunet", lambda *args, **kwargs: [_detection()])
    dark = np.zeros((240, 240, 3), dtype=np.uint8)
    assert process_selfie(dark).status == "rejected_quality"

    blurry = np.full((240, 240, 3), 127, dtype=np.uint8)
    assert process_selfie(blurry).status == "rejected_quality"


def test_crop_does_not_mutate_source():
    image = load_image(PROJECT_ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg")
    original = image.copy()

    result = process_selfie(image)

    assert result.status == "ready"
    assert np.array_equal(image, original)
