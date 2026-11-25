"""Calibrate/evaluate an SFace distance threshold from an authorized pair file.

Expected CSV columns: pair_id, subject_a, subject_b, label, distance.
Labels: 1 means same person; 0 means different people. Distances are computed
separately from aligned SFace embeddings and must not be fabricated.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.verification.calibration import (
    calibrate_eer_threshold,
    evaluate_threshold,
    roc_auc,
    split_pairs_by_subject,
)


INPUT = ROOT / "data/pairs/embedding_distances.csv"
OUTPUT = ROOT / "experiments/calibration_metrics.json"


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Fichier de paires manquant : {INPUT}. Aucune calibration n'a été exécutée."
        )
    with INPUT.open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))
    if not pairs or not {"pair_id", "subject_a", "subject_b", "label", "distance"}.issubset(pairs[0]):
        raise ValueError("Le CSV doit contenir pair_id, subject_a, subject_b, label, distance.")
    if len({row["pair_id"] for row in pairs}) != len(pairs):
        raise ValueError("pair_id doit être unique.")

    for row in pairs:
        row["label"] = int(row["label"])
        row["distance"] = float(row["distance"])
    train, test, dropped = split_pairs_by_subject(pairs)
    calibration = calibrate_eer_threshold(
        [row["distance"] for row in train], [row["label"] for row in train]
    )
    test_metrics = evaluate_threshold(
        [row["distance"] for row in test],
        [row["label"] for row in test],
        calibration["threshold"],
    )
    result = {
        "model": "SFace",
        "metric": "cosine_distance",
        "split_method": "identity_disjoint; cross-partition pairs discarded",
        "train_pairs": len(train),
        "test_pairs": len(test),
        "dropped_cross_partition_pairs": len(dropped),
        "calibration": calibration,
        "test": {**test_metrics, "roc_auc": roc_auc(
            [row["distance"] for row in test], [row["label"] for row in test]
        )},
    }
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Résultats écrits dans {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
