import pytest

from src.verification.calibration import (
    calibrate_eer_threshold,
    evaluate_threshold,
    roc_auc,
    split_pairs_by_subject,
)


def test_perfectly_separated_scores_calibrate_and_evaluate():
    distances = [0.1, 0.2, 0.8, 0.9]
    labels = [1, 1, 0, 0]

    calibrated = calibrate_eer_threshold(distances, labels)
    test = evaluate_threshold(distances, labels, calibrated["threshold"])

    assert 0.2 <= calibrated["threshold"] < 0.8
    assert calibrated["eer"] == pytest.approx(0.0)
    assert test["precision"] == pytest.approx(1.0)
    assert test["recall"] == pytest.approx(1.0)
    assert roc_auc(distances, labels) == pytest.approx(1.0)


def test_subject_split_keeps_identities_disjoint_and_drops_cross_pairs():
    pairs = [
        {"pair_id": "a1", "subject_a": "a", "subject_b": "a", "label": 1},
        {"pair_id": "b1", "subject_a": "b", "subject_b": "b", "label": 1},
        {"pair_id": "c1", "subject_a": "c", "subject_b": "c", "label": 1},
        {"pair_id": "d1", "subject_a": "d", "subject_b": "d", "label": 1},
        {"pair_id": "ab", "subject_a": "a", "subject_b": "b", "label": 0},
        {"pair_id": "cd", "subject_a": "c", "subject_b": "d", "label": 0},
        {"pair_id": "ac", "subject_a": "a", "subject_b": "c", "label": 0},
        {"pair_id": "bd", "subject_a": "b", "subject_b": "d", "label": 0},
    ]

    train, test, dropped = split_pairs_by_subject(pairs, test_fraction=0.5, random_seed=7)
    train_ids = {row[k] for row in train for k in ("subject_a", "subject_b")}
    test_ids = {row[k] for row in test for k in ("subject_a", "subject_b")}

    assert train and test and dropped
    assert train_ids.isdisjoint(test_ids)


def test_invalid_class_distribution_is_rejected():
    with pytest.raises(ValueError):
        calibrate_eer_threshold([0.1, 0.2], [1, 1])
