import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.detection.face_detector_yunet import detect_faces_yunet
from src.detection.primary_face_selector import extract_face, select_primary_face


def test_no_detections_returns_no_face():
    result = select_primary_face([], (400, 600))

    assert result.status == "no_face"
    assert result.box is None


def test_secondary_only_in_right_half_is_indeterminate():
    result = select_primary_face([[420, 130, 55, 70]], (400, 600))

    assert result.status == "indeterminate"
    assert result.box is None


def test_similar_left_candidates_are_indeterminate():
    result = select_primary_face(
        [[100, 100, 100, 120], [250, 110, 95, 115]],
        (500, 800),
    )

    assert result.status == "indeterminate"
    assert "similaire" in result.reason


def test_extract_face_clips_margin_and_returns_copy():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    selection = select_primary_face([[0, 0, 20, 20]], image.shape[:2])

    crop = extract_face(image, selection, margin=0.5)

    assert crop.shape == (30, 30, 3)
    assert not np.shares_memory(crop, image)


def test_yunet_primary_selection_on_existing_document_dataset():
    project_root = Path(__file__).resolve().parents[1]
    image_root = project_root / "data/raw/comparison/document_mobile"
    manual_csv = project_root / "experiments/manual_evaluation.csv"
    references = {
        row["image"]: json.loads(row["ground_truth_boxes_xywh"])[0]
        for row in csv.DictReader(manual_csv.open(encoding="utf-8-sig"))
    }

    seen = 0
    selected = 0
    indeterminate = 0
    for image_path in sorted(image_root.rglob("*.jpg")):
        image = cv2.imread(str(image_path))
        assert image is not None
        faces = detect_faces_yunet(image, confidence=0.5)
        result = select_primary_face(faces, image.shape[:2])
        seen += 1

        if result.status == "selected":
            selected += 1
            ref = references[image_path.name]
            assert _iou(result.box, (ref["x"], ref["y"], ref["width"], ref["height"])) >= 0.5
        else:
            indeterminate += 1

    assert seen == 12
    assert selected == 9
    assert indeterminate == 3


def _iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0
