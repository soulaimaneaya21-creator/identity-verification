import numpy as np
import pytest

from src.verification.embedding_comparison import (
    compare_embeddings,
    cosine_distance,
    cosine_similarity,
    euclidean_distance,
    normalized_euclidean_distance,
)


def test_identical_vectors_have_zero_distance():
    vector = np.array([1.0, 2.0, 3.0])

    result = compare_embeddings(vector, vector)

    assert result["cosine_similarity"] == pytest.approx(1.0)
    assert result["cosine_distance"] == pytest.approx(0.0)
    assert result["euclidean_distance"] == pytest.approx(0.0)
    assert result["normalized_euclidean_distance"] == pytest.approx(0.0)


def test_cosine_is_invariant_to_positive_scale():
    a = np.array([1.0, 0.0])
    b = np.array([10.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(1.0)
    assert cosine_distance(a, b) == pytest.approx(0.0)
    assert euclidean_distance(a, b) == pytest.approx(9.0)


def test_opposite_vectors_have_maximal_cosine_distance():
    assert cosine_distance([1, 0], [-1, 0]) == pytest.approx(2.0)
    assert normalized_euclidean_distance([1, 0], [-1, 0]) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "a,b",
    [([], []), ([1, 2], [1]), ([0, 0], [1, 2]), ([float("nan")], [1])],
)
def test_invalid_embedding_pairs_are_rejected(a, b):
    with pytest.raises(ValueError):
        cosine_similarity(a, b)
