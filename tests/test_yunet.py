from pathlib import Path

import numpy as np

from src.detection.face_detector_yunet import detect_faces_yunet, draw_faces_yunet
from src.utils.image_utils import load_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "data/raw/comparison/document_mobile/normal/normal_02.jpg"


def test_yunet_returns_valid_detection_rows():
    image = load_image(SAMPLE_IMAGE)

    faces = detect_faces_yunet(image, confidence=0.5)

    assert len(faces) == 2
    assert np.asarray(faces).shape[1] == 15
    assert np.all(np.asarray(faces)[:, 14] >= 0.5)


def test_drawing_yunet_results_preserves_image_shape():
    image = load_image(SAMPLE_IMAGE)
    faces = detect_faces_yunet(image, confidence=0.5)
    result = draw_faces_yunet(image, faces)

    assert result.shape == image.shape
    assert not np.shares_memory(result, image)
