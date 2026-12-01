"""Streamlit interface for local 1:1 face-comparison experiments."""

import base64
import json
import os
from pathlib import Path
import sys

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.streamlit_upload_cleanup import clear_streamlit_uploads
from src.verification.result_presentation import format_detection, format_metric


API_BASE = os.getenv("IDENTITY_API_URL", "http://127.0.0.1:8000")
SESSION_COOKIE = "identity_session"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
RESULT_KEY = "verification_result"
PREVIEW_KEY = "verification_face_previews"
CONSENT_KEY = "verification_consent"


def _clear_result():
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(PREVIEW_KEY, None)


def _cleanup_uploads(files):
    return clear_streamlit_uploads(files)


def _process_comparison(card_key: str, selfie_key: str, current_epoch: int, card_camera_key: str, selfie_camera_key: str):
    state = st.session_state
    card_file = state.get(card_key) or state.get(card_camera_key)
    selfie_file = state.get(selfie_key) or state.get(selfie_camera_key)
    card_buffer = None
    selfie_buffer = None
    _clear_result()

    try:
        if not state.get(CONSENT_KEY):
            raise ValueError("Votre consentement est nécessaire avant l'analyse.")
        if card_file is None or selfie_file is None:
            raise ValueError("Chargez une image de carte et un selfie avant de lancer la comparaison.")
        if card_file.size > MAX_IMAGE_BYTES or selfie_file.size > MAX_IMAGE_BYTES:
            raise ValueError("Chaque image doit faire au plus 10 MiB.")
        session_cookie = st.context.cookies.get(SESSION_COOKIE)
        if not session_cookie:
            raise ValueError("Votre session n'est plus disponible. Connectez-vous à nouveau.")

        card_buffer = bytearray(card_file.getvalue())
        selfie_buffer = bytearray(selfie_file.getvalue())
        uploads = ((card_file, card_buffer, "card"), (selfie_file, selfie_buffer, "selfie"))
        files = {}
        for upload, content, field in uploads:
            content_type = getattr(upload, "type", "")
            if content_type not in {"image/jpeg", "image/png"}:
                raise ValueError("Formats acceptés : JPEG et PNG.")
            suffix = ".png" if content_type == "image/png" else ".jpg"
            files[field] = (f"{field}{suffix}", bytes(content), content_type)
        with st.spinner("Détection, alignement et comparaison en cours…"):
            response = requests.post(
                f"{API_BASE}/verify",
                files=files,
                cookies={SESSION_COOKIE: session_cookie},
                headers={"Origin": os.getenv("IDENTITY_FRONTEND_URL", "http://127.0.0.1:8501").rstrip("/")},
                timeout=(10, 180),
            )
        try:
            result = response.json()
        except ValueError:
            result = {"status": "ERROR", "code": "INVALID_RESPONSE", "reason": "Le serveur a retourné une réponse illisible."}
        previews = {}
        for key, field in (("card", "card_face_preview_jpeg_base64"), ("selfie", "selfie_face_preview_jpeg_base64")):
            encoded = result.pop(field, None)
            if encoded:
                try:
                    previews[key] = base64.b64decode(encoded, validate=True)
                except (ValueError, TypeError):
                    previews = {}
        if response.status_code == 401:
            result = {"status": "ERROR", "code": "SESSION_EXPIRED", "reason": "Votre session a expiré. Reconnectez-vous avant de relancer l'analyse."}
            previews = {}
        elif response.status_code == 403:
            result = {
                "status": "ERROR",
                "code": "REQUEST_FORBIDDEN",
                "reason": "La requête a été refusée par la protection CSRF. Rechargez l'application locale puis réessayez.",
            }
            previews = {}
        elif response.status_code == 413:
            result = {
                "status": "ERROR",
                "code": "FILE_TOO_LARGE",
                "reason": result.get("reason") or "La requête dépasse la limite de taille autorisée par l'API.",
            }
            previews = {}
        elif response.status_code == 422:
            result = {
                "status": "ERROR",
                "code": "INVALID_REQUEST",
                "reason": "L'API a rejeté la requête. Vérifiez les deux fichiers JPEG ou PNG et réessayez.",
            }
            previews = {}
        elif response.status_code >= 500:
            result = {
                "status": "ERROR",
                "code": "INTERNAL_ERROR",
                "reason": "Une erreur technique est survenue dans l'API locale pendant l'analyse.",
            }
            previews = {}
        elif response.status_code >= 400 and not result.get("reason"):
            result = {"status": "ERROR", "code": f"HTTP_{response.status_code}", "reason": "Le serveur n'a pas pu traiter les images."}
            previews = {}
        state[RESULT_KEY] = result
        state[PREVIEW_KEY] = previews
    except ValueError as exc:
        state[RESULT_KEY] = {
            "status": "ERROR",
            "code": "INVALID_INPUT",
            "reason": str(exc),
            "model": "SFace",
            "cosine_similarity": None,
            "cosine_distance": None,
            "threshold_used": None,
            "threshold_calibrated": False,
            "card_face_detection": None,
            "selfie_face_detection": None,
        }
        state[PREVIEW_KEY] = {}
    except requests.Timeout:
        state[RESULT_KEY] = {"status": "ERROR", "code": "TIMEOUT", "reason": "L'analyse a dépassé le délai autorisé. Réessayez avec des images plus petites."}
        state[PREVIEW_KEY] = {}
    except requests.RequestException:
        state[RESULT_KEY] = {"status": "ERROR", "code": "API_UNAVAILABLE", "reason": "L'API locale est indisponible. Vérifiez que FastAPI est démarré."}
        state[PREVIEW_KEY] = {}
    except Exception:
        state[RESULT_KEY] = {
            "status": "ERROR",
            "code": "INTERNAL_ERROR",
            "reason": "Une erreur technique est survenue pendant le traitement local.",
            "model": "SFace",
            "cosine_similarity": None,
            "cosine_distance": None,
            "threshold_used": None,
            "threshold_calibrated": False,
            "card_face_detection": None,
            "selfie_face_detection": None,
        }
        state[PREVIEW_KEY] = {}
    finally:
        # Best-effort zeroization of mutable buffers and decoded source arrays.
        for buffer in (card_buffer, selfie_buffer):
            if isinstance(buffer, bytearray):
                buffer[:] = b"\x00" * len(buffer)
        state[CONSENT_KEY] = False
        _cleanup_uploads((card_file, selfie_file))
        state["upload_epoch"] = current_epoch + 1


def _clear_all(card_key: str, selfie_key: str, current_epoch: int, card_camera_key: str, selfie_camera_key: str):
    files = tuple(st.session_state.get(key) for key in (card_key, selfie_key, card_camera_key, selfie_camera_key))
    _cleanup_uploads(files)
    _clear_result()
    st.session_state[CONSENT_KEY] = False
    st.session_state["upload_epoch"] = current_epoch + 1


def _discard_verification_state():
    if "upload_epoch" in st.session_state:
        epoch = int(st.session_state["upload_epoch"])
        _clear_all(
            f"card_upload_{epoch}",
            f"selfie_upload_{epoch}",
            epoch,
            f"card_camera_{epoch}",
            f"selfie_camera_{epoch}",
        )
    else:
        _clear_result()
        st.session_state[CONSENT_KEY] = False
    st.session_state["_verification_active"] = False


def _has_sensitive_verification_state() -> bool:
    state = st.session_state
    if state.get("_verification_active") or state.get(CONSENT_KEY) or state.get(RESULT_KEY) or state.get(PREVIEW_KEY):
        return True
    if "upload_epoch" not in state:
        return False
    epoch = int(state["upload_epoch"])
    return any(
        state.get(key)
        for key in (
            f"card_upload_{epoch}",
            f"selfie_upload_{epoch}",
            f"card_camera_{epoch}",
            f"selfie_camera_{epoch}",
        )
    )


st.set_page_config(page_title="Vérification faciale 1:1", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 1.8rem;}
.hero {padding: 2rem 2.2rem; border: 1px solid #d9e7f5; border-radius: 22px; background: linear-gradient(120deg,#edf5ff,#f9fbfe); color: #193b5b; margin: .5rem 0 1.3rem;}
.hero h1 {color: #163d63; font-size: 2.25rem; margin-bottom: .35rem;}
.hero p {color: #526b83; font-size: 1.05rem; max-width: 740px; margin-bottom: 0;}
.step-card {padding: 1rem; border: 1px solid #d9e2ec; border-radius: 16px; min-height: 118px; background: #fff;}
.step-number {color:#1769aa;font-weight:700;font-size:.85rem;letter-spacing:.08em;}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Identity Verification</h1><p>Comparez le portrait d’un document avec un selfie dans un parcours local, guidé et transparent.</p></div>', unsafe_allow_html=True)

# Session credentials now live only in a signed HttpOnly cookie. Remove phase-1
# bearer tokens that might still exist in a Streamlit session during hot reload.
st.session_state.pop("auth_token", None)
st.session_state.pop("current_user", None)
session_cookie = st.context.cookies.get(SESSION_COOKIE)
if not isinstance(session_cookie, str):
    session_cookie = None


if st.query_params.get("page") == "register":
    if _has_sensitive_verification_state():
        _discard_verification_state()
    st.subheader("Redirection vers l'inscription sécurisée…")
    st.html(
        f"<script>window.top.location.replace({json.dumps(f'{API_BASE}/auth/register/browser')});</script>",
        unsafe_allow_javascript=True,
    )
    st.link_button("Ouvrir la page d'inscription", f"{API_BASE}/auth/register/browser", type="primary")
    st.stop()


if not session_cookie:
    # A redirect after logout or an expired/revoked cookie must also discard
    # pending uploads and in-memory face previews from this Streamlit session.
    if _has_sensitive_verification_state():
        _discard_verification_state()
    if st.query_params.get("login") == "ok":
        st.error(
            "Le serveur a accepté la connexion, mais le cookie de session n'est pas arrivé dans l'application. "
            "Ouvrez Streamlit et FastAPI avec le même hôte (127.0.0.1) et utilisez HTTP avec IDENTITY_COOKIE_SECURE=false."
        )
        st.link_button("Réessayer la connexion", f"{API_BASE}/auth/login/browser", type="primary")
        st.stop()

    st.subheader("Redirection vers la connexion sécurisée…")
    st.html(
        f"<script>window.top.location.replace({json.dumps(f'{API_BASE}/auth/login/browser')});</script>",
        unsafe_allow_javascript=True,
    )
    st.link_button("Ouvrir la page de connexion", f"{API_BASE}/auth/login/browser", type="primary")
    st.stop()

try:
    profile_response = requests.get(
        f"{API_BASE}/auth/me", cookies={SESSION_COOKIE: session_cookie}, timeout=10
    )
except requests.RequestException:
    st.error("L'API locale est indisponible. L'accès à votre espace est suspendu.")
    st.link_button("Réessayer la connexion", f"{API_BASE}/auth/login/browser")
    st.stop()
if profile_response.status_code == 401:
    if _has_sensitive_verification_state():
        _discard_verification_state()
    if st.query_params.get("login") == "ok":
        st.error(
            "FastAPI a envoyé un cookie de session, mais l'API l'a refusé. "
            "Vérifiez que l'inscription, la connexion et l'application utilisent le même IDENTITY_AUTH_SECRET_KEY et la même base utilisateur."
        )
        st.link_button("Retourner à la connexion", f"{API_BASE}/auth/login/browser", type="primary")
        st.stop()
    st.warning("Votre session a expiré ou a été révoquée. Redirection vers la connexion…")
    st.html(
        f"<script>window.top.location.replace({json.dumps(f'{API_BASE}/auth/login/browser')});</script>",
        unsafe_allow_javascript=True,
    )
    st.link_button("Se reconnecter", f"{API_BASE}/auth/login/browser", type="primary")
    st.stop()
if not profile_response.ok:
    st.error(f"L'API a refusé l'accès à votre espace (HTTP {profile_response.status_code}). Vérifiez sa configuration et réessayez.")
    st.link_button("Ouvrir la connexion", f"{API_BASE}/auth/login/browser")
    st.stop()
user = profile_response.json()

st.sidebar.title("Identity Verification")
st.sidebar.caption(f"Connecté : {user['full_name']}")
if st.session_state.get("app_section") not in {"Accueil", "Profil"}:
    st.session_state["app_section"] = "Accueil"
st.sidebar.radio("Navigation", ["Accueil", "Profil"], key="app_section", label_visibility="collapsed")
st.sidebar.link_button("Se déconnecter", f"{API_BASE}/auth/logout/browser", use_container_width=True)
st.sidebar.caption("Session sécurisée · durée maximale 12 h")

section = st.session_state.get("app_section", "Accueil")
if section == "Accueil":
    st.session_state["_verification_active"] = True
elif st.session_state.get("_verification_active"):
    # Leaving the biometric screen clears staged images, result previews, and
    # consent so sensitive data does not remain while browsing other sections.
    _discard_verification_state()
if section == "Profil":
    st.title("Profil")
    st.write("Informations associées à votre compte.")
    st.text_input("Nom complet", value=user["full_name"], disabled=True)
    st.text_input("Adresse e-mail", value=user["email"], disabled=True)
    st.caption("Les données de compte sont conservées dans la base locale SQLite. Aucune vérification n'est enregistrée dans un historique.")
else:
    st.title("Identity Verification")
    st.caption("Vérifiez votre identité en comparant les informations visuelles de votre document avec un selfie.")
    st.info(
        "Les images sont envoyées à l'API locale pour l'analyse en mémoire. Le moteur ne les écrit pas sur disque. "
        "Les aperçus faciaux restent temporairement en mémoire jusqu'à leur effacement ou la fin de la session."
    )
    st.warning("Le score ne prouve pas une identité. Aucun seuil n'est calibré; le résultat normal reste INDETERMINATE.")
    consent = st.checkbox(
        "Je consens à l'envoi de ces deux images à l'API locale pour effectuer la comparaison faciale.",
        key=CONSENT_KEY,
    )
    if not consent:
        st.caption("Donnez votre consentement avant de choisir ou capturer les images.")

    if "upload_epoch" not in st.session_state:
        st.session_state["upload_epoch"] = 0
    epoch = int(st.session_state["upload_epoch"])
    card_key = f"card_upload_{epoch}"
    selfie_key = f"selfie_upload_{epoch}"
    card_camera_key = f"card_camera_{epoch}"
    selfie_camera_key = f"selfie_camera_{epoch}"

    left, right = st.columns(2)
    with left:
        st.subheader("1 · Carte d'identité")
        st.caption("Document entier visible, net, bien éclairé, sans reflet important.")
        card_file = st.file_uploader(
            "Importer une image JPEG ou PNG (10 MiB maximum)",
            type=["jpg", "jpeg", "png"],
            key=card_key,
            on_change=_clear_result,
            disabled=not consent,
        )
        card_camera = st.camera_input(
            "Ou photographier le document",
            key=card_camera_key,
            on_change=_clear_result,
            disabled=not consent,
        )
        card_file = card_file or card_camera
        if card_file is not None:
            if card_file.size > MAX_IMAGE_BYTES:
                st.error("La carte dépasse la limite de 10 MiB.")
            else:
                st.image(card_file.getvalue(), caption="Aperçu temporaire du document", use_container_width=True)
    with right:
        st.subheader("2 · Selfie")
        st.caption("Un seul visage, centré, net, sans lunettes sombres ni forte ombre.")
        selfie_file = st.file_uploader(
            "Importer un selfie JPEG ou PNG (10 MiB maximum)",
            type=["jpg", "jpeg", "png"],
            key=selfie_key,
            on_change=_clear_result,
            disabled=not consent,
        )
        selfie_camera = st.camera_input(
            "Ou prendre un selfie",
            key=selfie_camera_key,
            on_change=_clear_result,
            disabled=not consent,
        )
        selfie_file = selfie_file or selfie_camera
        if selfie_file is not None:
            if selfie_file.size > MAX_IMAGE_BYTES:
                st.error("Le selfie dépasse la limite de 10 MiB.")
            else:
                st.image(selfie_file.getvalue(), caption="Aperçu temporaire du selfie", use_container_width=True)

    files_ready = bool(
        card_file and selfie_file
        and card_file.size <= MAX_IMAGE_BYTES
        and selfie_file.size <= MAX_IMAGE_BYTES
    )
    st.button(
        "Lancer l'analyse",
        type="primary",
        disabled=not (consent and files_ready),
        on_click=_process_comparison,
        args=(card_key, selfie_key, epoch, card_camera_key, selfie_camera_key),
    )
    if consent and (card_file is None or selfie_file is None):
        st.caption("Si la caméra est bloquée ou indisponible, utilisez l'importation de fichier.")

    result = st.session_state.get(RESULT_KEY)
    previews = st.session_state.get(PREVIEW_KEY, {})
    if result:
        st.divider()
        st.subheader("Résultat de la comparaison")
        status = result.get("status", "ERROR")
        if status == "MATCH":
            st.success("Correspondance selon le seuil calibré")
        elif status == "NO MATCH":
            st.error("La mesure est sous le seuil de correspondance")
        elif status == "INDETERMINATE":
            st.warning("Résultat indéterminé · aucune décision d'identité n'a été produite")
        else:
            st.error(f"Analyse non aboutie ({result.get('code', 'UNKNOWN')})")
        st.write(result.get("interpretation") or result.get("reason", "Aucune interprétation disponible."))
        if result.get("reason") and result.get("reason") != result.get("interpretation"):
            st.caption(f"Détail : {result['reason']}")
        st.caption(result.get("conclusion", "Conclusion : aucune décision d'identité n'a été produite."))
        if result.get("cosine_similarity") is not None:
            first, second = st.columns(2)
            with first:
                st.metric("Similarité cosinus", format_metric(result.get("cosine_similarity")))
            with second:
                st.metric("Distance cosinus", format_metric(result.get("cosine_distance")))
            st.caption(f"Seuil de décision : {result.get('threshold_display', 'Non calibré')}.")
        face_cols = st.columns(2)
        with face_cols[0]:
            st.markdown("**Portrait extrait de la carte**")
            if previews.get("card"):
                st.image(previews["card"], caption="Recadrage facial uniquement", use_container_width=True)
            st.caption(format_detection(result.get("card_face_detection")))
        with face_cols[1]:
            st.markdown("**Visage extrait du selfie**")
            if previews.get("selfie"):
                st.image(previews["selfie"], caption="Recadrage facial uniquement", use_container_width=True)
            st.caption(format_detection(result.get("selfie_face_detection")))
        st.button(
            "Recommencer",
            on_click=_clear_all,
            args=(card_key, selfie_key, epoch, card_camera_key, selfie_camera_key),
        )
