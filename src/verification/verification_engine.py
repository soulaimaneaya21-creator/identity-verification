"""Local end-to-end verification pipeline with calibrated decisions disabled."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from src.detection.face_detector_yunet import detect_faces_yunet
from src.detection.primary_face_selector import extract_face, select_primary_face
from src.detection.selfie_face_extractor import process_selfie
from src.recognition.embedding_extractor import EmbeddingExtractionError, extract_embedding
from src.recognition.face_alignment import align_face
from src.verification.embedding_comparison import compare_embeddings
from src.verification.result_presentation import conclude_result, explain_result, threshold_label


@dataclass(frozen=True)
class VerificationOutcome:
    status: str
    code: str
    reason: str
    model: str = "SFace"
    cosine_similarity: Optional[float] = None
    cosine_distance: Optional[float] = None
    threshold_used: Optional[float] = None
    threshold_calibrated: bool = False
    card_face_detection: Optional[Dict[str, Any]] = None
    selfie_face_detection: Optional[Dict[str, Any]] = None
    card_face_preview: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    selfie_face_preview: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def to_dict(self):
        """Return JSON-safe metadata; biometric preview arrays are never serialized."""
        result = {
            "status": self.status,
            "code": self.code,
            "reason": self.reason,
            "model": self.model,
            "cosine_similarity": self.cosine_similarity,
            "cosine_distance": self.cosine_distance,
            "threshold_used": self.threshold_used,
            "threshold_calibrated": self.threshold_calibrated,
            "card_face_detection": self.card_face_detection,
            "selfie_face_detection": self.selfie_face_detection,
        }
        result["threshold_display"] = threshold_label(result)
        result["interpretation"] = explain_result(result)
        result["conclusion"] = conclude_result(result)
        return result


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
    card_detection = {
        "detector": "YuNet",
        "count": len(card_faces),
        "selection_status": card_selection.status,
        "selected_box_xywh": list(card_selection.box) if card_selection.box else None,
        "confidence": (
            float(card_faces[card_selection.face_index][14])
            if card_selection.face_index is not None
            else None
        ),
    }
    if card_selection.status != "selected":
        return VerificationOutcome(
            "INDETERMINATE",
            "PRIMARY_PORTRAIT_INDETERMINATE",
            card_selection.reason,
            card_face_detection=card_detection,
        )

    selfie = process_selfie(selfie_image)
    selfie_detection = {
        "detector": "YuNet",
        "count": selfie.detection_count,
        "status": selfie.status,
        "box_xywh": list(selfie.box) if selfie.box else None,
        "confidence": selfie.confidence,
    }
    if selfie.status != "ready" or selfie.landmarks is None:
        return VerificationOutcome(
            "ERROR",
            f"SELFIE_{selfie.status.upper()}",
            selfie.reason,
            card_face_detection=card_detection,
            selfie_face_detection=selfie_detection,
        )

    card_landmarks = np.asarray(card_faces[card_selection.face_index][4:14], dtype=np.float32).reshape(5, 2)
    card_preview = None
    card_embedding = None
    selfie_embedding = None
    card_aligned = None
    selfie_aligned = None
    try:
        card_preview = extract_face(card_image, card_selection, margin=0.15)
        card_aligned = align_face(card_image, card_landmarks)
        selfie_aligned = align_face(selfie_image, selfie.landmarks)
        card_embedding = extract_embedding(card_aligned)
        selfie_embedding = extract_embedding(selfie_aligned)
        scores = compare_embeddings(card_embedding, selfie_embedding)
    except (ValueError, EmbeddingExtractionError) as exc:
        return VerificationOutcome(
            "ERROR", "EMBEDDING_FAILED", str(exc),
            card_face_detection=card_detection,
            selfie_face_detection=selfie_detection,
        )
    finally:
        # Best-effort removal of embedding references from the local pipeline.
        # Python cannot guarantee secure erasure of previously allocated memory.
        for embedding in (card_embedding, selfie_embedding):
            if isinstance(embedding, np.ndarray):
                embedding.fill(0)
        for aligned in (card_aligned, selfie_aligned):
            if isinstance(aligned, np.ndarray):
                aligned.fill(0)

    return VerificationOutcome(
        "INDETERMINATE",
        "THRESHOLD_NOT_CALIBRATED",
        "La distance est calculée, mais aucun seuil n'a été validé sur des paires adaptées.",
        cosine_similarity=scores["cosine_similarity"],
        cosine_distance=scores["cosine_distance"],
        card_face_detection=card_detection,
        selfie_face_detection=selfie_detection,
        card_face_preview=card_preview,
        selfie_face_preview=selfie.face_crop,
    )
