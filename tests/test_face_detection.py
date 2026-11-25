from pathlib import Path

import numpy as np

from src.detection.face_detector_haar import detect_faces, draw_faces
from src.utils.image_utils import load_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "data/raw/comparison/document_mobile/normal/normal_02.jpg"


def test_haar_detects_a_face_on_existing_document():
    image = load_image(SAMPLE_IMAGE)

    faces = detect_faces(image)

    assert len(faces) > 0
    assert np.asarray(faces).shape[1] == 4


def test_drawing_detections_returns_image_of_same_shape():
    image = load_image(SAMPLE_IMAGE)
    result = draw_faces(image, [(10, 10, 20, 20)])

    assert result.shape == image.shape
    assert not np.shares_memory(result, image)
