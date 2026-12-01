"""Quality-gated single-face extraction for a submitted selfie."""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.detection.face_detector_yunet import detect_faces_yunet


@dataclass(frozen=True)
class SelfieResult:
    status: str
    reason: str
    face_crop: Optional[np.ndarray] = None
    box: Optional[Tuple[int, int, int, int]] = None
    landmarks: Optional[np.ndarray] = None
    confidence: Optional[float] = None
    brightness: Optional[float] = None
    sharpness: Optional[float] = None
    detection_count: int = 0


def process_selfie(
    image: np.ndarray,
    *,
    min_image_side: int = 160,
    min_face_side: int = 80,
    min_brightness: float = 40.0,
    max_brightness: float = 230.0,
    min_sharpness: float = 20.0,
    margin: float = 0.20,
) -> SelfieResult:
    """Validate a BGR selfie, require one usable face, and return its crop.

    The quality thresholds are configurable engineering defaults. They have
    not been calibrated on a real selfie dataset and should be documented and
    re-evaluated before any operational use.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        return SelfieResult("invalid_image", "Format attendu : image BGR uint8 à trois canaux.")

    height, width = image.shape[:2]
    if min_image_side <= 0 or min_face_side <= 0:
        raise ValueError("Les dimensions minimales doivent être positives.")
    if min(height, width) < min_image_side:
        return SelfieResult(
            "rejected_quality",
            f"Résolution trop faible : côté minimal {min(height, width)} px; minimum {min_image_side} px.",
        )
    if not 0.0 <= margin <= 1.0:
        raise ValueError("margin doit être compris entre 0 et 1.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    detections = detect_faces_yunet(image, confidence=0.5)
    if len(detections) == 0:
        return SelfieResult(
            "no_face", "Aucun visage détecté.", brightness=brightness, sharpness=sharpness,
            detection_count=0,
        )
    if len(detections) > 1:
        return SelfieResult(
            "multiple_faces",
            f"{len(detections)} visages détectés; un selfie avec un seul visage est requis.",
            brightness=brightness,
            sharpness=sharpness,
            detection_count=len(detections),
        )

    detection = np.asarray(detections[0], dtype=float).reshape(-1)
    if detection.size < 15 or not np.isfinite(detection[:15]).all():
        return SelfieResult(
            "invalid_detection", "La sortie YuNet est incomplète ou non finie.",
            brightness=brightness, sharpness=sharpness, detection_count=1,
        )

    x, y, box_width, box_height = detection[:4]
    if box_width < min_face_side or box_height < min_face_side:
        return SelfieResult(
            "rejected_quality",
            f"Visage trop petit : {box_width:.0f}×{box_height:.0f} px; minimum {min_face_side} px.",
            brightness=brightness,
            sharpness=sharpness,
            detection_count=1,
        )
    if brightness < min_brightness or brightness > max_brightness:
        return SelfieResult(
            "rejected_quality",
            f"Luminosité moyenne hors plage [{min_brightness:.0f}, {max_brightness:.0f}].",
            brightness=brightness,
            sharpness=sharpness,
            detection_count=1,
        )
    if sharpness < min_sharpness:
        return SelfieResult(
            "rejected_quality",
            f"Image potentiellement floue : variance Laplacien {sharpness:.1f} < {min_sharpness:.1f}.",
            brightness=brightness,
            sharpness=sharpness,
            detection_count=1,
        )

    pad_x = int(round(box_width * margin))
    pad_y = int(round(box_height * margin))
    x1 = max(0, int(np.floor(x)) - pad_x)
    y1 = max(0, int(np.floor(y)) - pad_y)
    x2 = min(width, int(np.ceil(x + box_width)) + pad_x)
    y2 = min(height, int(np.ceil(y + box_height)) + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return SelfieResult(
            "invalid_detection", "La boîte du visage ne recouvre pas l'image.",
            brightness=brightness, sharpness=sharpness, detection_count=1,
        )

    landmarks = detection[4:14].reshape(5, 2).astype(np.float32)
    return SelfieResult(
        "ready",
        "Un visage unique a été détecté et les contrôles de qualité configurés sont satisfaits.",
        face_crop=crop.copy(),
        box=(int(round(x)), int(round(y)), int(round(box_width)), int(round(box_height))),
        landmarks=landmarks,
        confidence=float(detection[14]),
        brightness=brightness,
        sharpness=sharpness,
        detection_count=1,
    )
