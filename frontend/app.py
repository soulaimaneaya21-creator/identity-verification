"""Streamlit interface for local 1:1 face-comparison experiments."""

from pathlib import Path
import sys

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.pdf_report import generate_verification_pdf
from src.verification.verification_engine import verify_identity


MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _clear_old_result():
    st.session_state.pop("outcome", None)


st.set_page_config(page_title="Vérification faciale 1:1", page_icon="🔎", layout="wide")
st.title("Identity Verification: ID Cards and Selfies")
st.caption("Prototype local de comparaison faciale 1:1 — résultat expérimental, seuil non calibré.")

with st.expander("À propos de cette démonstration", expanded=True):
    st.write(
        "L'application extrait le portrait d'un document et le visage d'un selfie, "
        "puis calcule une mesure de similarité SFace. Les images sont traitées "
        "localement et ne sont pas enregistrées par le moteur. La mesure n'est pas "
        "une probabilité d'identité civile."
    )
    st.warning(
        "Aucun seuil n'a été calibré sur des paires carte-selfie adaptées. "
        "Les vérifications restent donc INDETERMINATE. Ce prototype ne vérifie "
        "ni l'authenticité du document, ni la vivacité de la personne."
    )

left, right = st.columns(2)
with left:
    st.subheader("1. Carte d'identité")
    card_file = st.file_uploader("Importer le recto", type=["jpg", "jpeg", "png"], key="card_file", on_change=_clear_old_result)
    if card_file is not None:
        st.image(card_file.getvalue(), caption="Aperçu local de la carte", use_container_width=True)
with right:
    st.subheader("2. Selfie")
    selfie_file = st.file_uploader("Importer un selfie contenant un seul visage", type=["jpg", "jpeg", "png"], key="selfie_file", on_change=_clear_old_result)
    if selfie_file is not None:
        st.image(selfie_file.getvalue(), caption="Aperçu local du selfie", use_container_width=True)

if st.button("Lancer la comparaison", type="primary", disabled=not (card_file and selfie_file)):
    card_bytes = card_file.getvalue()
    selfie_bytes = selfie_file.getvalue()
    if len(card_bytes) > MAX_IMAGE_BYTES or len(selfie_bytes) > MAX_IMAGE_BYTES:
        st.session_state["outcome"] = None
        st.error("Chaque image doit faire au plus 10 MiB.")
    else:
        card = cv2.imdecode(np.frombuffer(card_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        selfie = cv2.imdecode(np.frombuffer(selfie_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if card is None or selfie is None:
            st.session_state["outcome"] = None
            st.error("Un fichier ne peut pas être décodé comme image.")
        else:
            try:
                with st.spinner("Détection, alignement et calcul SFace en cours…"):
                    st.session_state["outcome"] = verify_identity(card, selfie).to_dict()
            except Exception:
                st.session_state["outcome"] = {
                    "status": "ERROR",
                    "code": "INTERNAL_ERROR",
                    "reason": "Une erreur technique est survenue pendant le traitement local.",
                    "model": "SFace",
                }

outcome = st.session_state.get("outcome")
if outcome:
    st.divider()
    st.subheader("Résultat")
    if outcome["status"] == "INDETERMINATE":
        st.info(f"{outcome['status']} — {outcome.get('reason', '')}")
    elif outcome["status"] == "ERROR":
        st.error(f"Erreur technique ({outcome.get('code', 'UNKNOWN')}) : {outcome.get('reason', '')}")
    else:
        st.success(outcome["status"])

    cosine = outcome.get("cosine_similarity")
    distance = outcome.get("cosine_distance")
    metric_left, metric_right = st.columns(2)
    metric_left.metric("Similarité cosinus", f"{cosine:.4f}" if cosine is not None else "—")
    metric_right.metric("Distance cosinus", f"{distance:.4f}" if distance is not None else "—")
    st.caption("Ces mesures décrivent la proximité des embeddings. Elles ne représentent pas une probabilité d'identité.")

    pdf = generate_verification_pdf(outcome)
    st.download_button(
        "Télécharger le rapport PDF",
        data=pdf,
        file_name="rapport_verification_faciale.pdf",
        mime="application/pdf",
    )

st.divider()
st.caption("Prototype PFA — traitement local, sans historique utilisateur ni stockage permanent d'embeddings.")
