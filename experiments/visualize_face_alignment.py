"""Create a before/after preview using a sample from the document dataset."""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.selfie_face_extractor import process_selfie
from src.recognition.face_alignment import align_face
from src.utils.image_utils import load_image


def main():
    # A document image is used only as a visual technical example; it is not a selfie validation sample.
    image_path = ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"
    output_dir = ROOT / "data/processed/alignment_preview"
    output_dir.mkdir(parents=True, exist_ok=True)
    image = load_image(image_path)
    result = process_selfie(image)
    if result.status != "ready":
        raise RuntimeError(f"Exemple inutilisable pour l'alignement : {result.reason}")

    aligned = align_face(image, result.landmarks)
    before = cv2.resize(result.face_crop, (224, 224))
    after = cv2.resize(aligned, (224, 224))
    preview = cv2.hconcat([before, after])
    cv2.putText(preview, "Avant (crop YuNet)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(preview, "Apres (aligne 112x112)", (232, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(str(output_dir / "before_crop.png"), result.face_crop)
    cv2.imwrite(str(output_dir / "after_aligned_112.png"), aligned)
    cv2.imwrite(str(output_dir / "before_after_preview.jpg"), preview)
    print(f"Aperçu enregistré dans : {output_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
