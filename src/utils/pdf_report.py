"""Generate a privacy-minimal PDF summary without source images or embeddings."""

from datetime import datetime
from io import BytesIO
from typing import Any, Mapping, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


TIMEZONE = ZoneInfo("Africa/Casablanca")


def generate_verification_pdf(
    outcome: Any,
    *,
    report_id: Optional[str] = None,
    generated_at: Optional[datetime] = None,
) -> bytes:
    """Return a PDF byte string; input may be an outcome dataclass or mapping."""
    data: Mapping[str, Any] = outcome if isinstance(outcome, Mapping) else outcome.to_dict()
    report_id = report_id or uuid4().hex[:12].upper()
    generated_at = generated_at or datetime.now(TIMEZONE)

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title="Rapport technique de vérification faciale",
        author="Identity Verification Prototype",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallFrench", parent=styles["BodyText"], fontSize=9, leading=13, alignment=TA_LEFT))

    similarity = data.get("cosine_similarity")
    distance = data.get("cosine_distance")
    score_rows = [
        ["Statut", escape(str(data.get("status", "INDETERMINATE")))],
        ["Code", escape(str(data.get("code", "UNKNOWN")))],
        ["Modèle", escape(str(data.get("model", "SFace")))],
        ["Similarité cosinus", f"{float(similarity):.6f}" if similarity is not None else "Non calculée"],
        ["Distance cosinus", f"{float(distance):.6f}" if distance is not None else "Non calculée"],
        ["Seuil de décision", "Non calibré — aucune décision match/non-match appliquée"],
    ]
    table = Table(score_rows, colWidths=[48 * mm, 112 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2F7")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#182230")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))

    story = [
        Paragraph("Rapport technique de vérification faciale", styles["Title"]),
        Spacer(1, 4 * mm),
        Paragraph(f"Identifiant technique : {escape(report_id)}", styles["BodyText"]),
        Paragraph(f"Généré le : {generated_at.astimezone(TIMEZONE).isoformat(timespec='seconds')}", styles["BodyText"]),
        Spacer(1, 7 * mm),
        table,
        Spacer(1, 7 * mm),
        Paragraph("Message", styles["Heading2"]),
        Paragraph(escape(str(data.get("reason", "Aucun détail disponible."))), styles["SmallFrench"]),
        Spacer(1, 7 * mm),
        Paragraph("Limites du prototype", styles["Heading2"]),
        Paragraph(
            "Ce rapport décrit une mesure expérimentale de similarité faciale. Le seuil n'est pas calibré sur des paires carte-selfie adaptées; le résultat reste indéterminé. Le système ne vérifie ni l'authenticité administrative du document, ni la présence physique de la personne (vivacité). La similarité n'est pas une probabilité d'identité civile.",
            styles["SmallFrench"],
        ),
        Spacer(1, 5 * mm),
        Paragraph("Aucune image source ni aucun embedding biométrique n'est inclus dans ce rapport.", styles["SmallFrench"]),
    ]
    document.build(story)
    return buffer.getvalue()
