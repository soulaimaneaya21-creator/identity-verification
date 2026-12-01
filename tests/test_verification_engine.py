from pathlib import Path

import numpy as np

import src.verification.verification_engine as engine
from src.utils.image_utils import load_image
from src.verification.verification_engine import verify_identity


ROOT = Path(__file__).resolve().parents[1]


def test_valid_pipeline_returns_distance_but_no_uncalibrated_match(monkeypatch):
    embeddings = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    vectors = iter(embeddings)
    monkeypatch.setattr(engine, "extract_embedding", lambda image: next(vectors))
    card = load_image(ROOT / "data/raw/comparison/document_mobile/normal/normal_02.jpg")
    selfie = load_image(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg")

    result = verify_identity(card, selfie)

    assert result.status == "INDETERMINATE"
    assert result.code == "THRESHOLD_NOT_CALIBRATED"
    assert result.cosine_distance == 1.0
    assert result.cosine_similarity == 0.0
    assert result.threshold_used is None
    assert result.threshold_calibrated is False
    assert result.card_face_detection["detector"] == "YuNet"
    assert result.card_face_detection["selected_box_xywh"] is not None
    assert result.selfie_face_detection["count"] == 1
    assert result.card_face_preview.size > 0
    assert result.selfie_face_preview.size > 0
    assert "card_face_preview" not in result.to_dict()
    assert "0.000000" in result.to_dict()["interpretation"] or "seuil" in result.to_dict()["interpretation"].lower()
    assert all(np.count_nonzero(vector) == 0 for vector in embeddings)


def test_ambiguous_card_does_not_continue_to_embedding(monkeypatch):
    def fail_if_called(_image):
        raise AssertionError("Embedding should not be extracted")

    monkeypatch.setattr(engine, "extract_embedding", fail_if_called)
    card = load_image(ROOT / "data/raw/comparison/document_mobile/normal/normal_01.jpg")
    selfie = load_image(ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg")

    result = verify_identity(card, selfie)

    assert result.status == "INDETERMINATE"
    assert result.code == "PRIMARY_PORTRAIT_INDETERMINATE"


def test_invalid_card_returns_technical_error():
    result = verify_identity(None, np.zeros((240, 240, 3), dtype=np.uint8))

    assert result.status == "ERROR"
    assert result.code == "INVALID_CARD_IMAGE"
