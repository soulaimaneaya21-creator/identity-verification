"""Run the conservative YuNet primary-portrait selector on the 12 images."""

import csv
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.face_detector_yunet import detect_faces_yunet
from src.detection.primary_face_selector import extract_face, select_primary_face


IMAGE_ROOT = ROOT / "data/raw/comparison/document_mobile"
MANUAL_CSV = ROOT / "experiments/manual_evaluation.csv"
OUTPUT_CSV = ROOT / "experiments/primary_face_selection_results.csv"
CROP_DIR = ROOT / "data/processed/primary_face_crops"


def _iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def main():
    with MANUAL_CSV.open(encoding="utf-8-sig", newline="") as file:
        references = {
            row["image"]: json.loads(row["ground_truth_boxes_xywh"])[0]
            for row in csv.DictReader(file)
        }

    CROP_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in sorted(IMAGE_ROOT.rglob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Image illisible : {image_path}")

        detections = detect_faces_yunet(image, confidence=0.5)
        selection = select_primary_face(detections, image.shape[:2])
        selected_score = ""
        crop_relative_path = ""
        reference_iou = ""
        box = selection.box

        if selection.status == "selected" and box is not None:
            selected_score = round(float(detections[selection.face_index][14]), 4)
            crop = extract_face(image, selection, margin=0.15)
            crop_path = CROP_DIR / f"{image_path.stem}_primary.png"
            if not cv2.imwrite(str(crop_path), crop):
                raise OSError(f"Impossible d'enregistrer le visage : {crop_path}")
            crop_relative_path = crop_path.relative_to(ROOT).as_posix()

            reference = references[image_path.name]
            reference_box = (
                reference["x"], reference["y"],
                reference["width"], reference["height"],
            )
            reference_iou = round(_iou(box, reference_box), 4)

        rows.append({
            "image": image_path.name,
            "yunet_faces": len(detections),
            "selection_status": selection.status,
            "selected_box_xywh": json.dumps(box) if box else "",
            "selected_confidence": selected_score,
            "primary_reference_iou": reference_iou,
            "crop_path": crop_relative_path,
            "reason": selection.reason,
        })
        print(f"{image_path.name}: {selection.status} {box or ''}")

    fields = [
        "image", "yunet_faces", "selection_status", "selected_box_xywh",
        "selected_confidence", "primary_reference_iou", "crop_path", "reason",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    selected = sum(row["selection_status"] == "selected" for row in rows)
    print(f"Sélections confirmées: {selected}/{len(rows)}")
    print(f"Résultats: {OUTPUT_CSV.relative_to(ROOT)}")
    print(f"Visages extraits: {CROP_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
