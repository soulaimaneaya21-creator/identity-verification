"""Identity-disjoint splitting and threshold metrics for pair distances."""

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def split_pairs_by_subject(
    pairs: Sequence[dict],
    test_fraction: float = 0.2,
    random_seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Split by identity; discard cross-partition negative pairs to prevent leakage.

    Returns ``(train_pairs, test_pairs, dropped_cross_partition_pairs)``.
    Every subject in the test partition is absent from training.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction doit être compris entre 0 et 1.")
    subjects = sorted({str(pair[k]) for pair in pairs for k in ("subject_a", "subject_b")})
    if len(subjects) < 2:
        raise ValueError("Il faut au moins deux identités pour séparer les données.")
    test_count = max(1, int(round(len(subjects) * test_fraction)))
    if test_count >= len(subjects):
        test_count = len(subjects) - 1

    rng = np.random.default_rng(random_seed)
    best = None
    for _ in range(2000):
        shuffled = rng.permutation(subjects)
        test_subjects = set(shuffled[:test_count])
        train, test, dropped = [], [], []
        for pair in pairs:
            a, b = str(pair["subject_a"]), str(pair["subject_b"])
            a_is_test, b_is_test = a in test_subjects, b in test_subjects
            if a_is_test != b_is_test:
                dropped.append(pair)
            elif a_is_test:
                test.append(pair)
            else:
                train.append(pair)
        train_labels = {int(row["label"]) for row in train}
        test_labels = {int(row["label"]) for row in test}
        if train_labels == {0, 1} and test_labels == {0, 1}:
            score = len(train) + len(test)
            if best is None or score > best[0]:
                best = (score, train, test, dropped)
                if not dropped:
                    break
    if best is None:
        raise ValueError(
            "Impossible de créer des ensembles d'identités disjoints avec des paires des deux classes."
        )
    return best[1], best[2], best[3]


def _pair_arrays(distances: Iterable[float], labels: Iterable[int]):
    d = np.asarray(list(distances), dtype=np.float64).reshape(-1)
    y = np.asarray(list(labels), dtype=np.int8).reshape(-1)
    if d.size == 0 or d.shape != y.shape:
        raise ValueError("distances et labels doivent être non vides et de même longueur.")
    if not np.isfinite(d).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Les distances doivent être finies et labels codés 0=négatif, 1=positif.")
    if not np.any(y == 1) or not np.any(y == 0):
        raise ValueError("Chaque ensemble doit contenir des paires positives et négatives.")
    return d, y


def evaluate_threshold(distances: Iterable[float], labels: Iterable[int], threshold: float) -> Dict[str, float]:
    """Evaluate lower-is-more-similar distances at one threshold."""
    d, y = _pair_arrays(distances, labels)
    predicted_same = d <= threshold
    positive = y == 1
    negative = ~positive
    tp = int(np.sum(predicted_same & positive))
    fp = int(np.sum(predicted_same & negative))
    fn = int(np.sum(~predicted_same & positive))
    tn = int(np.sum(~predicted_same & negative))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    frr = fn / (fn + tp) if fn + tp else 0.0
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "far": far, "frr": frr,
    }


def calibrate_eer_threshold(distances: Iterable[float], labels: Iterable[int]) -> Dict[str, float]:
    """Select the training threshold that minimizes |FAR - FRR| (EER criterion)."""
    d, y = _pair_arrays(distances, labels)
    thresholds = np.concatenate(([np.nextafter(d.min(), -np.inf)], np.unique(d), [np.nextafter(d.max(), np.inf)]))
    candidates = [evaluate_threshold(d, y, threshold) for threshold in thresholds]
    chosen = min(candidates, key=lambda row: (abs(row["far"] - row["frr"]), row["far"] + row["frr"]))
    return {
        "threshold": chosen["threshold"],
        "eer": (chosen["far"] + chosen["frr"]) / 2.0,
        "far_at_threshold": chosen["far"],
        "frr_at_threshold": chosen["frr"],
    }


def roc_auc(distances: Iterable[float], labels: Iterable[int]) -> float:
    """Compute ROC AUC for distances where smaller indicates a match."""
    d, y = _pair_arrays(distances, labels)
    thresholds = np.concatenate(([np.nextafter(d.min(), -np.inf)], np.unique(d), [np.nextafter(d.max(), np.inf)]))
    points = []
    for threshold in thresholds:
        result = evaluate_threshold(d, y, threshold)
        points.append((result["far"], result["recall"]))
    points.sort(key=lambda point: (point[0], point[1]))
    x, y_values = np.asarray(points).T
    return float(np.trapezoid(y_values, x))
