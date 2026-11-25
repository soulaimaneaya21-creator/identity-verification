"""Validated distance functions for comparing two facial embeddings."""

from typing import Dict

import numpy as np


def _validated_pair(embedding_a, embedding_b):
    a = np.asarray(embedding_a, dtype=np.float64).reshape(-1)
    b = np.asarray(embedding_b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        raise ValueError("Les embeddings doivent être deux vecteurs non vides de même dimension.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Les embeddings doivent contenir uniquement des valeurs finies.")
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        raise ValueError("Un embedding nul ne peut pas être comparé.")
    return a, b


def cosine_similarity(embedding_a, embedding_b) -> float:
    """Return cosine similarity in [-1, 1]."""
    a, b = _validated_pair(embedding_a, embedding_b)
    score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.clip(score, -1.0, 1.0))


def cosine_distance(embedding_a, embedding_b) -> float:
    """Return cosine distance (1 - cosine similarity), in [0, 2]."""
    return 1.0 - cosine_similarity(embedding_a, embedding_b)


def euclidean_distance(embedding_a, embedding_b) -> float:
    """Return raw Euclidean distance; its scale depends on embedding norms."""
    a, b = _validated_pair(embedding_a, embedding_b)
    return float(np.linalg.norm(a - b))


def normalized_euclidean_distance(embedding_a, embedding_b) -> float:
    """Return Euclidean distance after L2-normalizing both embeddings."""
    a, b = _validated_pair(embedding_a, embedding_b)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.linalg.norm(a - b))


def compare_embeddings(embedding_a, embedding_b) -> Dict[str, float]:
    """Calculate complementary metrics without making an identity decision."""
    return {
        "cosine_similarity": cosine_similarity(embedding_a, embedding_b),
        "cosine_distance": cosine_distance(embedding_a, embedding_b),
        "euclidean_distance": euclidean_distance(embedding_a, embedding_b),
        "normalized_euclidean_distance": normalized_euclidean_distance(embedding_a, embedding_b),
    }
