"""Measure local CPU SFace embedding latency and process RSS on one sample."""

import csv
import os
import sys
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.selfie_face_extractor import process_selfie
from src.recognition.embedding_extractor import extract_embedding
from src.recognition.face_alignment import align_face
from src.utils.image_utils import load_image


def main():
    image_path = ROOT / "data/raw/comparison/document_mobile/inclined/inclined_01.jpg"
    image = load_image(image_path)
    face = process_selfie(image)
    if face.status != "ready":
        raise RuntimeError(f"Image de démonstration inutilisable : {face.reason}")
    aligned = align_face(image, face.landmarks)

    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss / (1024 * 1024)
    start = time.perf_counter()
    embedding = extract_embedding(aligned)
    first_call_ms = (time.perf_counter() - start) * 1000

    for _ in range(2):
        extract_embedding(aligned)
    warm_ms = []
    for _ in range(10):
        start = time.perf_counter()
        extract_embedding(aligned)
        warm_ms.append((time.perf_counter() - start) * 1000)

    rss_after = process.memory_info().rss / (1024 * 1024)
    weight_path = ROOT / "models/.deepface/weights/face_recognition_sface_2021dec.onnx"
    from deepface import DeepFace

    model = DeepFace.build_model(model_name="SFace", task="facial_recognition")
    session_providers = model.model.get_providers()
    row = {
        "model": "SFace",
        "engine": "ONNX Runtime " + ";".join(session_providers),
        "sample": image_path.name,
        "embedding_dimensions": embedding.shape[0],
        "weights_mb": round(weight_path.stat().st_size / (1024 * 1024), 2),
        "first_call_ms": round(first_call_ms, 2),
        "warmup_calls": 2,
        "warm_calls": len(warm_ms),
        "warm_median_ms": round(float(statistics.median(warm_ms)), 2),
        "warm_mean_ms": round(float(statistics.mean(warm_ms)), 2),
        "warm_p95_ms": round(float(np.percentile(warm_ms, 95)), 2),
        "rss_before_model_mb": round(rss_before, 2),
        "rss_after_model_mb": round(rss_after, 2),
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "providers_available": ";".join(onnxruntime.get_available_providers()),
        "interpretation": "Une image documentaire synthétique; premier appel modèle déjà en cache; les mesures ne valident pas l'exactitude d'identité.",
    }
    output = ROOT / "experiments/sface_cpu_benchmark.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(row)
    print(f"Résultat : {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
