"""Local end-to-end verification pipeline with calibrated decisions disabled."""

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from src.detection.face_detector_yunet import detect_faces_yunet
from src.detection.primary_face_selector import select_primary_face
from src.detection.selfie_face_extractor import process_selfie
from src.recognition.embedding_extractor import EmbeddingExtractionError, extract_embedding
from src.recognition.face_alignment import align_face
from src.verification.embedding_comparison import compare_embeddings


@dataclass(frozen=True)
class VerificationOutcome:
    status: str
    code: str
    reason: str
    model: str = "SFace"
    cosine_similarity: Optional[float] = None
    cosine_distance: Optional[float] = None

    def to_dict(self):
        return asdict(self)


def verify_identity(card_image: np.ndarray, selfie_image: np.ndarray) -> VerificationOutcome:
    """Run the local pipeline and return INDETERMINATE until threshold calibration.

    This function deliberately does not apply a default or library-provided
    threshold. Technical failures are returned distinctly from an undecided
    but successfully scored pair.
    """
    if not isinstance(card_image, np.ndarray) or card_image.ndim != 3 or card_image.shape[2] != 3:
        return VerificationOutcome("ERROR", "INVALID_CARD_IMAGE", "La carte doit être une image couleur valide.")

    card_faces = detect_faces_yunet(card_image, confidence=0.5)
    card_selection = select_primary_face(card_faces, card_image.shape[:2])
    if card_selection.status != "selected":
        return VerificationOutcome(
            "INDETERMINATE",
            "PRIMARY_PORTRAIT_INDETERMINATE",
            card_selection.reason,
        )

    selfie = process_selfie(selfie_image)
    if selfie.status != "ready" or selfie.landmarks is None:
        return VerificationOutcome(
            "ERROR",
            f"SELFIE_{selfie.status.upper()}",
            selfie.reason,
        )

    card_landmarks = np.asarray(card_faces[card_selection.face_index][4:14], dtype=np.float32).reshape(5, 2)
    try:
        card_aligned = align_face(card_image, card_landmarks)
        selfie_aligned = align_face(selfie_image, selfie.landmarks)
        card_embedding = extract_embedding(card_aligned)
        selfie_embedding = extract_embedding(selfie_aligned)
    except (ValueError, EmbeddingExtractionError) as exc:
        return VerificationOutcome("ERROR", "EMBEDDING_FAILED", str(exc))

    scores = compare_embeddings(card_embedding, selfie_embedding)
    return VerificationOutcome(
        "INDETERMINATE",
        "THRESHOLD_NOT_CALIBRATED",
        "La distance est calculée, mais aucun seuil n'a été validé sur des paires adaptées.",
        cosine_similarity=scores["cosine_similarity"],
        cosine_distance=scores["cosine_distance"],
    )
