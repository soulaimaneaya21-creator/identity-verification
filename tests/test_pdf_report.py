from datetime import datetime, timezone

from src.utils.pdf_report import generate_verification_pdf


def test_pdf_report_is_generated_without_source_images_or_embeddings():
    outcome = {
        "status": "INDETERMINATE",
        "code": "THRESHOLD_NOT_CALIBRATED",
        "model": "SFace",
        "cosine_similarity": 0.83,
        "cosine_distance": 0.17,
        "reason": "Seuil non calibré.",
    }

    pdf = generate_verification_pdf(
        outcome,
        report_id="TEST-123",
        generated_at=datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc),
    )

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000
    assert b"/Subtype /Image" not in pdf
