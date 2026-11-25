"""Five-landmark geometric alignment for YuNet detections.

YuNet outputs landmarks in this order: right eye, left eye, nose tip,
right mouth corner, left mouth corner. The target layout below is an
application-defined 112x112 template, not a recognition-model standard.
"""

from typing import Tuple

import cv2
import numpy as np


_TEMPLATE_112 = np.array(
    [
        [38.0, 44.0],  # right eye (image-left for a frontal face)
        [74.0, 44.0],  # left eye
        [56.0, 62.0],  # nose tip
        [42.0, 82.0],  # right mouth corner
        [70.0, 82.0],  # left mouth corner
    ],
    dtype=np.float32,
)


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    output_size: Tuple[int, int] = (112, 112),
) -> np.ndarray:
    """Align a BGR image from five YuNet points to a fixed canvas.

    ``landmarks`` must be the five absolute image points from a YuNet row.
    The returned image remains BGR uint8; pixel normalization is intentionally
    left to the selected recognition model's documented preprocessing.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("image doit être une image BGR uint8 à trois canaux.")
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("landmarks doit avoir la forme (5, 2) et contenir des valeurs finies.")
    if len(output_size) != 2:
        raise ValueError("output_size doit être (largeur, hauteur).")
    output_width, output_height = map(int, output_size)
    if output_width < 32 or output_height < 32:
        raise ValueError("La sortie doit mesurer au moins 32×32 pixels.")

    target = _TEMPLATE_112.copy()
    target[:, 0] *= output_width / 112.0
    target[:, 1] *= output_height / 112.0
    transform, _ = cv2.estimateAffinePartial2D(
        points,
        target,
        method=cv2.LMEDS,
    )
    if transform is None or not np.isfinite(transform).all():
        raise ValueError("Impossible de calculer la transformation d'alignement.")

    return cv2.warpAffine(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
