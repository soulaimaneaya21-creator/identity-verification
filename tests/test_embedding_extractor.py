import numpy as np
import pytest

import src.recognition.embedding_extractor as embedding_module
from src.recognition.embedding_extractor import (
    EmbeddingExtractionError,
    extract_embedding,
)


class FakeDeepFace:
    result = [{"embedding": [0.25] * 128}]
    call_kwargs = None

    @classmethod
    def represent(cls, **kwargs):
        cls.call_kwargs = kwargs
        return cls.result


def test_extract_embedding_uses_sface_without_redetecting(monkeypatch):
    FakeDeepFace.result = [{"embedding": [0.25] * 128}]
    monkeypatch.setattr(embedding_module, "_load_deepface", lambda: FakeDeepFace)
    face = np.zeros((112, 112, 3), dtype=np.uint8)

    result = extract_embedding(face)

    assert result.shape == (128,)
    assert result.dtype == np.float32
    assert FakeDeepFace.call_kwargs["model_name"] == "SFace"
    assert FakeDeepFace.call_kwargs["detector_backend"] == "skip"
    assert FakeDeepFace.call_kwargs["align"] is False


@pytest.mark.parametrize(
    "image",
    [np.zeros((100, 100, 3), dtype=np.uint8), np.zeros((112, 112), dtype=np.uint8)],
)
def test_invalid_input_shape_is_rejected(image):
    with pytest.raises(ValueError):
        extract_embedding(image)


@pytest.mark.parametrize(
    "result",
    [[], [{"embedding": [0.1] * 127}], [{"embedding": [float("nan")] * 128}]],
)
def test_bad_deepface_results_are_rejected(monkeypatch, result):
    FakeDeepFace.result = result
    monkeypatch.setattr(embedding_module, "_load_deepface", lambda: FakeDeepFace)

    with pytest.raises(EmbeddingExtractionError):
        extract_embedding(np.zeros((112, 112, 3), dtype=np.uint8))


def test_deepface_runtime_errors_are_wrapped(monkeypatch):
    class BrokenDeepFace:
        @staticmethod
        def represent(**kwargs):
            raise RuntimeError("backend failure")

    monkeypatch.setattr(embedding_module, "_load_deepface", lambda: BrokenDeepFace)

    with pytest.raises(EmbeddingExtractionError, match="backend failure"):
        extract_embedding(np.zeros((112, 112, 3), dtype=np.uint8))
