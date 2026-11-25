"""DeepFace SFace embedding extraction using the ONNX Runtime backend."""

import os
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "SFace"
EMBEDDING_DIMENSION = 128

# DeepFace otherwise writes model weights to the user's home directory.
# Keep downloaded model files inside the project's ignored models folder.
os.environ.setdefault("DEEPFACE_HOME", str(PROJECT_ROOT / "models"))
# DeepFace prints emoji-prefixed logs that can fail on Windows cp1252 consoles.
# Keep library logs quiet; application errors are raised as Python exceptions.
os.environ.setdefault("DEEPFACE_LOG_LEVEL", "51")


class EmbeddingExtractionError(RuntimeError):
    """Raised when DeepFace cannot produce one valid face embedding."""


def _load_deepface() -> Any:
    from deepface import DeepFace

    return DeepFace


def extract_embedding(aligned_face: np.ndarray) -> np.ndarray:
    """Return a finite 128-value SFace embedding from an aligned BGR face.

    Input images are expected to be 112x112 uint8 BGR arrays produced by
    ``align_face``. The image is passed to DeepFace in memory and is not saved.
    """
    if (
        not isinstance(aligned_face, np.ndarray)
        or aligned_face.shape != (112, 112, 3)
        or aligned_face.dtype != np.uint8
    ):
        raise ValueError("aligned_face doit être une image BGR uint8 de forme (112, 112, 3).")

    try:
        deepface = _load_deepface()
        results = deepface.represent(
            img_path=aligned_face,
            model_name=MODEL_NAME,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            normalization="base",
            max_faces=1,
        )
    except Exception as exc:
        raise EmbeddingExtractionError(f"Échec d'extraction avec DeepFace/SFace : {exc}") from exc

    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        raise EmbeddingExtractionError("DeepFace n'a pas retourné exactement un embedding.")
    raw_embedding = results[0].get("embedding")
    if raw_embedding is None:
        raise EmbeddingExtractionError("Le résultat DeepFace ne contient pas de champ embedding.")

    embedding = np.asarray(raw_embedding, dtype=np.float32)
    if embedding.shape != (EMBEDDING_DIMENSION,):
        raise EmbeddingExtractionError(
            f"Dimension inattendue pour SFace : {embedding.shape}; attendu ({EMBEDDING_DIMENSION},)."
        )
    if not np.isfinite(embedding).all():
        raise EmbeddingExtractionError("L'embedding contient des valeurs non finies.")
    return embedding
