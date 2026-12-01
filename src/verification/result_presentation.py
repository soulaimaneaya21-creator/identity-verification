"""Shared human-readable wording and formatting for UI and PDF results."""

from typing import Any, Mapping


def format_metric(value: Any) -> str:
    return f"{float(value):.6f}" if value is not None else "Non calculée"


def threshold_label(data: Mapping[str, Any]) -> str:
    threshold = data.get("threshold_used")
    calibrated = bool(data.get("threshold_calibrated"))
    if threshold is None or not calibrated:
        return "Non calibré — aucune décision MATCH/NO MATCH appliquée"
    return f"{float(threshold):.6f} (calibré)"


def format_detection(detection: Any) -> str:
    if not detection:
        return "Détection non disponible."
    count = int(detection.get("count", 0))
    label = f"YuNet : {count} visage(s) détecté(s)."
    state = detection.get("selection_status") or detection.get("status")
    if state:
        label += f" Sélection : {state}."
    box = detection.get("selected_box_xywh") or detection.get("box_xywh")
    if box:
        label += " Boîte (x, y, largeur, hauteur) : " + ", ".join(str(int(value)) for value in box) + "."
    confidence = detection.get("confidence")
    if confidence is not None:
        label += f" Confiance : {float(confidence):.4f}."
    return label


def explain_result(data: Mapping[str, Any]) -> str:
    code = data.get("code")
    status = data.get("status")
    if code == "THRESHOLD_NOT_CALIBRATED":
        return (
            "Le traitement a calculé les mesures de similarité, mais aucune décision "
            "d'identité n'est possible sans seuil validé sur des paires adaptées."
        )
    if code == "PRIMARY_PORTRAIT_INDETERMINATE":
        return "Le portrait principal n'a pas pu être sélectionné sans ambiguïté."
    if status == "ERROR":
        return "Le traitement n'a pas produit de comparaison exploitable. Consultez le détail technique ci-dessous."
    if status == "MATCH":
        return "La mesure satisfait le seuil de décision calibré pour ce protocole."
    if status == "NO MATCH":
        return "La mesure ne satisfait pas le seuil de décision calibré pour ce protocole."
    return str(data.get("reason") or "Résultat indéterminé.")


def conclude_result(data: Mapping[str, Any]) -> str:
    status = data.get("status")
    if status == "INDETERMINATE" and not data.get("threshold_calibrated"):
        return (
            "Conclusion : résultat indéterminé. Le prototype ne valide ni ne rejette "
            "l'identité tant qu'un seuil n'a pas été calibré et évalué."
        )
    if status == "MATCH":
        return "Conclusion : MATCH selon le seuil calibré et le protocole indiqué."
    if status == "NO MATCH":
        return "Conclusion : NO MATCH selon le seuil calibré et le protocole indiqué."
    return "Conclusion : aucune décision d'identité n'a été produite."
