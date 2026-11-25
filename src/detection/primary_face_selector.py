"""Conservative selection of a document's primary portrait from YuNet results.

This heuristic is calibrated only for the 12 document images currently in
``data/raw/comparison/document_mobile``. It assumes the principal portrait is
in the left half of the image. For other layouts or ambiguous detections it
returns ``indeterminate`` rather than guessing.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


Box = Tuple[int, int, int, int]


@dataclass(frozen=True)
class FaceSelection:
    """Selection result with an explicit status and an optional face box."""

    status: str
    face_index: Optional[int]
    box: Optional[Box]
    reason: str
    candidate_count: int


def select_primary_face(
    faces: Sequence,
    image_shape: Tuple[int, int],
    *,
    max_center_x_fraction: float = 0.50,
    min_width_fraction: float = 0.075,
    min_height_fraction: float = 0.06,
    ambiguity_area_ratio: float = 1.35,
) -> FaceSelection:
    """Choose a likely primary portrait using size and document position.

    ``faces`` accepts YuNet rows (15 values) or boxes in ``(x, y, w, h)``
    format. A face is eligible when it is large enough relative to the image
    and its horizontal center is in the left half. If two eligible faces have
    similar areas, the result is indeterminate.
    """
    if len(image_shape) < 2:
        raise ValueError("image_shape doit contenir hauteur et largeur.")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("Les dimensions de l'image doivent être positives.")
    if not 0.0 < max_center_x_fraction <= 1.0:
        raise ValueError("max_center_x_fraction doit être dans ]0, 1].")
    if not 0.0 <= min_width_fraction < 1.0:
        raise ValueError("min_width_fraction doit être dans [0, 1].")
    if not 0.0 <= min_height_fraction < 1.0:
        raise ValueError("min_height_fraction doit être dans [0, 1].")
    if ambiguity_area_ratio < 1.0:
        raise ValueError("ambiguity_area_ratio doit être supérieur ou égal à 1.")

    if faces is None or len(faces) == 0:
        return FaceSelection("no_face", None, None, "Aucun visage détecté.", 0)

    eligible = []
    valid_count = 0
    for index, face in enumerate(faces):
        values = np.asarray(face, dtype=float).reshape(-1)
        if values.size < 4 or not np.isfinite(values[:4]).all():
            continue
        x, y, box_width, box_height = values[:4]
        if box_width <= 0 or box_height <= 0:
            continue
        valid_count += 1
        center_fraction = (x + box_width / 2.0) / width
        if (
            center_fraction <= max_center_x_fraction
            and box_width / width >= min_width_fraction
            and box_height / height >= min_height_fraction
        ):
            area = box_width * box_height
            eligible.append((area, index, x, y, box_width, box_height))

    if not eligible:
        reason = (
            "Aucun candidat ne satisfait les critères de taille et de position; "
            "le portrait principal peut être manqué ou situé dans une autre zone."
        )
        return FaceSelection("indeterminate", None, None, reason, valid_count)

    eligible.sort(key=lambda item: item[0], reverse=True)
    if len(eligible) > 1 and eligible[0][0] / eligible[1][0] < ambiguity_area_ratio:
        return FaceSelection(
            "indeterminate",
            None,
            None,
            "Plusieurs candidats de taille similaire rendent la sélection ambiguë.",
            len(eligible),
        )

    _, index, x, y, box_width, box_height = eligible[0]
    box = (int(round(x)), int(round(y)), int(round(box_width)), int(round(box_height)))
    return FaceSelection(
        "selected",
        index,
        box,
        "Candidat de taille suffisante dans la zone gauche du document.",
        len(eligible),
    )


def extract_face(image: np.ndarray, selection: FaceSelection, margin: float = 0.15) -> np.ndarray:
    """Extract the selected face with a proportional margin, clipped to image."""
    if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
        raise ValueError("image doit être un tableau NumPy valide.")
    if selection.status != "selected" or selection.box is None:
        raise ValueError("Impossible d'extraire un visage sans sélection confirmée.")
    if not 0.0 <= margin <= 1.0:
        raise ValueError("margin doit être compris entre 0 et 1.")

    x, y, box_width, box_height = selection.box
    pad_x = int(round(box_width * margin))
    pad_y = int(round(box_height * margin))
    height, width = image.shape[:2]
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + box_width + pad_x)
    y2 = min(height, y + box_height + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("La boîte sélectionnée ne recouvre pas l'image.")
    return crop.copy()
