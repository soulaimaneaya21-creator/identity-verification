"""Authentication routes and shared bearer-token dependency."""

import html
import os
import secrets
from urllib.parse import urlsplit

from fastapi import APIRouter, Cookie, Depends, Form, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from src.api import auth

router = APIRouter(prefix="/auth", tags=["authentication"])
FRONTEND_URL = os.getenv("IDENTITY_FRONTEND_URL", "http://127.0.0.1:8501")
CSRF_MAX_AGE = 600


def _cookie_secure() -> bool:
    return os.getenv("IDENTITY_COOKIE_SECURE", "false").strip().lower() in {"1", "true", "yes"}


def _session_cookie_options() -> dict:
    return {
        "key": auth.SESSION_COOKIE_NAME,
        "max_age": auth.SESSION_SECONDS,
        "httponly": True,
        "secure": _cookie_secure(),
        "samesite": "lax",
        "path": "/",
    }


def _origin(url: str) -> str:
    parsed = urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _csrf_serializer() -> URLSafeTimedSerializer:
    secret = os.getenv("IDENTITY_AUTH_SECRET_KEY", "")
    if len(secret) < 32:
        raise HTTPException(status_code=503, detail="Configuration de session indisponible.")
    return URLSafeTimedSerializer(secret, salt="identity-verification-browser-csrf-v1")


def _new_csrf_token() -> str:
    return _csrf_serializer().dumps(secrets.token_urlsafe(24))


def _csrf_token_is_valid(token: str) -> bool:
    try:
        _csrf_serializer().loads(token, max_age=CSRF_MAX_AGE)
        return True
    except (BadSignature, SignatureExpired):
        return False


def _login_html(error: str = "", email: str = "", csrf_token: str = "", nonce: str = "") -> str:
    message = f'<p class="error">{html.escape(error)}</p>' if error else ""
    return f"""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Connexion · Identity Verification</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f3f7fb;color:#17324d;font:16px Arial,sans-serif;min-height:100vh;display:grid;place-items:center}}
    main{{width:min(92vw,440px);background:white;padding:36px;border:1px solid #dce6f0;border-radius:20px;box-shadow:0 18px 50px #16395614}}
    .mark{{width:46px;height:46px;border-radius:14px;background:#e8f2ff;color:#1769aa;display:grid;place-items:center;font-size:24px}}
    .brand{{margin:10px 0 0;color:#1769aa;font-size:13px;font-weight:700;letter-spacing:.04em}}h1{{font-size:26px;margin:16px 0 8px}}p{{line-height:1.5;color:#61758b}}label{{display:block;font-size:14px;font-weight:600;margin:18px 0 7px}}
    input{{width:100%;padding:12px 13px;border:1px solid #cbd8e5;border-radius:10px;font-size:16px}}button{{width:100%;margin-top:24px;padding:13px;border:0;border-radius:10px;background:#1769aa;color:white;font-size:16px;font-weight:700;cursor:pointer}}button[aria-disabled="true"]{{opacity:.65;cursor:wait;pointer-events:none}}
    .password-toggle{{display:flex;align-items:center;gap:8px;margin-top:10px;font-size:14px;font-weight:400}}.password-toggle input{{width:auto;margin:0}}
    .error{{padding:11px;background:#fff1f0;color:#9f2520;border-radius:9px}}small{{display:block;margin-top:18px;color:#718399}}a{{display:block;margin-top:18px;color:#1769aa;text-align:center}}
    </style><main><div class="mark">✓</div><p class="brand">IDENTITY VERIFICATION</p><h1>Se connecter</h1><p>Accédez à votre espace de vérification.</p>{message}
    <form method="post" action="/auth/login/browser"><input type="hidden" name="csrf_token" value="{html.escape(csrf_token, quote=True)}"><label for="email">Adresse e-mail</label><input id="email" name="email" type="email" maxlength="254" autocomplete="username" required value="{html.escape(email, quote=True)}">
    <label for="password">Mot de passe</label><input id="password" name="password" type="password" maxlength="128" autocomplete="current-password" required>
    <label class="password-toggle"><input id="show-password" type="checkbox"> Afficher le mot de passe</label>
    <button type="submit">Se connecter</button></form><small>La session reste active sur cet appareil pendant 12 heures ou jusqu'à votre déconnexion.</small>
    <a href="/auth/register/browser">Vous n'avez pas de compte ? S'inscrire</a></main>
    <script nonce="{html.escape(nonce, quote=True)}">let pending=false;const form=document.querySelector('form');form.addEventListener('submit',function(event){{if(pending){{event.preventDefault();return}}pending=true;const button=form.querySelector('button[type=submit]');button.setAttribute('aria-disabled','true');button.textContent='Connexion…'}});document.getElementById('show-password').addEventListener('change',function(){{document.getElementById('password').type=this.checked?'text':'password'}});</script></html>"""


def _register_html(
    error: str = "", full_name: str = "", email: str = "", csrf_token: str = "", nonce: str = ""
) -> str:
    message = f'<p class="error">{html.escape(error)}</p>' if error else ""
    return f"""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Inscription · Identity Verification</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f3f7fb;color:#17324d;font:16px Arial,sans-serif;min-height:100vh;display:grid;place-items:center}}
    main{{width:min(92vw,440px);background:white;padding:36px;border:1px solid #dce6f0;border-radius:20px;box-shadow:0 18px 50px #16395614}}
    .mark{{width:46px;height:46px;border-radius:14px;background:#e8f2ff;color:#1769aa;display:grid;place-items:center;font-size:24px}}
    .brand{{margin:10px 0 0;color:#1769aa;font-size:13px;font-weight:700;letter-spacing:.04em}}h1{{font-size:26px;margin:16px 0 8px}}p{{line-height:1.5;color:#61758b}}label{{display:block;font-size:14px;font-weight:600;margin:16px 0 7px}}
    input{{width:100%;padding:12px 13px;border:1px solid #cbd8e5;border-radius:10px;font-size:16px}}button{{width:100%;margin-top:24px;padding:13px;border:0;border-radius:10px;background:#1769aa;color:white;font-size:16px;font-weight:700;cursor:pointer}}button[aria-disabled="true"]{{opacity:.65;cursor:wait;pointer-events:none}}
    .error{{padding:11px;background:#fff1f0;color:#9f2520;border-radius:9px}}small{{display:block;margin-top:8px;color:#718399}}a{{display:block;margin-top:18px;color:#1769aa;text-align:center}}
    </style><main><div class="mark">✓</div><p class="brand">IDENTITY VERIFICATION</p><h1>Créer votre compte</h1><p>Inscrivez-vous pour accéder à votre espace de vérification.</p>{message}
    <form method="post" action="/auth/register/browser"><input type="hidden" name="csrf_token" value="{html.escape(csrf_token, quote=True)}">
    <label for="full_name">Nom complet</label><input id="full_name" name="full_name" type="text" minlength="2" maxlength="100" autocomplete="name" required value="{html.escape(full_name, quote=True)}">
    <label for="email">Adresse e-mail</label><input id="email" name="email" type="email" maxlength="254" autocomplete="email" required value="{html.escape(email, quote=True)}">
    <label for="password">Mot de passe</label><input id="password" name="password" type="password" minlength="12" maxlength="128" autocomplete="new-password" required>
    <label for="confirm_password">Confirmer le mot de passe</label><input id="confirm_password" name="confirm_password" type="password" minlength="12" maxlength="128" autocomplete="new-password" required>
    <button type="submit">Créer mon compte</button></form><small>12 caractères minimum. La session sera ouverte après l'inscription.</small>
    <a href="/auth/login/browser">Vous avez déjà un compte ? Se connecter</a></main>
    <script nonce="{html.escape(nonce, quote=True)}">let pending=false;const form=document.querySelector('form');form.addEventListener('submit',function(event){{if(pending){{event.preventDefault();return}}const a=document.getElementById('password');const b=document.getElementById('confirm_password');if(a.value!==b.value){{event.preventDefault();b.setCustomValidity('Les mots de passe ne correspondent pas.');b.reportValidity()}}else{{b.setCustomValidity('');pending=true;const button=form.querySelector('button[type=submit]');button.setAttribute('aria-disabled','true');button.textContent='Création du compte…'}}}});document.getElementById('confirm_password').addEventListener('input',function(){{this.setCustomValidity('')}});</script></html>"""


def _secure_html_headers(response: HTMLResponse, nonce: str | None = None) -> HTMLResponse:
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    script_policy = f"script-src 'nonce-{nonce}'" if nonce else "script-src 'none'"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; style-src 'unsafe-inline'; "
        f"{script_policy}; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    )
    return response


def _logout_html() -> str:
    return """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Déconnexion · Identity Verification</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f3f7fb;color:#17324d;font:16px Arial,sans-serif;min-height:100vh;display:grid;place-items:center}
    main{width:min(92vw,440px);background:white;padding:36px;border:1px solid #dce6f0;border-radius:20px;text-align:center}h1{font-size:24px}
    p{line-height:1.5;color:#61758b}button{width:100%;margin-top:18px;padding:13px;border:0;border-radius:10px;background:#1769aa;color:white;font-size:16px;font-weight:700;cursor:pointer}
    a{display:block;margin-top:18px;color:#1769aa}
    </style><main><h1>Déconnexion</h1><p>Confirmez la fermeture de votre session Identity Verification.</p>
    <form method="post" action="/auth/logout/browser"><button type="submit">Confirmer la déconnexion</button></form>
    <a href="__FRONTEND_URL__">Retour à l'application</a></main></html>""".replace(
        "__FRONTEND_URL__", html.escape(FRONTEND_URL, quote=True)
    )


def _check_same_origin(request: Request, *, allowed_frontend: bool = False) -> None:
    origin = request.headers.get("origin", "")
    allowed = {_origin(str(request.base_url))}
    if allowed_frontend:
        allowed.add(_origin(FRONTEND_URL))
    if origin not in allowed:
        raise HTTPException(status_code=403, detail="Origine de la requête invalide.")


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


def current_user(
    authorization: str = Header(default=""),
    identity_session: str | None = Cookie(default=None, alias=auth.SESSION_COOKIE_NAME),
) -> dict:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        token = identity_session or ""
    if not token:
        raise HTTPException(status_code=401, detail="Authentification requise.")
    try:
        return auth.authenticate(token)
    except auth.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/register", status_code=201)
def create_account(payload: RegisterRequest):
    try:
        return auth.register(payload.full_name, payload.email, payload.password)
    except auth.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/login")
def create_session(payload: LoginRequest):
    try:
        token, user = auth.login(payload.email, payload.password)
        return {"access_token": token, "token_type": "bearer", "expires_in": auth.SESSION_SECONDS, "user": user}
    except auth.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/login/browser", response_class=HTMLResponse)
def browser_login_page():
    csrf_token = _new_csrf_token()
    nonce = secrets.token_urlsafe(18)
    return _secure_html_headers(HTMLResponse(_login_html(csrf_token=csrf_token, nonce=nonce)), nonce)


@router.post("/login/browser")
def browser_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    csrf_token: str = Form(...),
):
    _check_same_origin(request)
    if not _csrf_token_is_valid(csrf_token):
        new_csrf_token = _new_csrf_token()
        nonce = secrets.token_urlsafe(18)
        return _secure_html_headers(
            HTMLResponse(
                _login_html("Le formulaire a expiré. Rechargez la page puis réessayez.", csrf_token=new_csrf_token, nonce=nonce),
                status_code=403,
            ),
            nonce,
        )
    try:
        token, _user = auth.login(email, password)
    except auth.AuthError as exc:
        nonce = secrets.token_urlsafe(18)
        return _secure_html_headers(
            HTMLResponse(_login_html(str(exc), email, _new_csrf_token(), nonce), status_code=exc.status_code), nonce
        )
    response = RedirectResponse(f"{FRONTEND_URL}?login=ok", status_code=303)
    response.set_cookie(value=token, **_session_cookie_options())
    return response


@router.get("/register/browser", response_class=HTMLResponse)
def browser_register_page():
    csrf_token = _new_csrf_token()
    nonce = secrets.token_urlsafe(18)
    return _secure_html_headers(
        HTMLResponse(_register_html(csrf_token=csrf_token, nonce=nonce)), nonce
    )


@router.post("/register/browser")
def browser_register(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    csrf_token: str = Form(...),
):
    _check_same_origin(request)
    if not _csrf_token_is_valid(csrf_token):
        error = "Le formulaire a expiré. Rechargez la page puis réessayez."
        status_code = 403
    elif password != confirm_password:
        error = "Les deux mots de passe ne correspondent pas."
        status_code = 400
    else:
        try:
            # Check session configuration before creating an account so a
            # missing signing key cannot leave an account that cannot sign in.
            auth._serializer()
            auth.register(full_name, email, password)
            token, _user = auth.login(email, password)
        except auth.AuthError as exc:
            error = str(exc)
            status_code = exc.status_code
        else:
            response = RedirectResponse(f"{FRONTEND_URL}?login=ok", status_code=303)
            response.set_cookie(value=token, **_session_cookie_options())
            return response

    nonce = secrets.token_urlsafe(18)
    csrf_token = _new_csrf_token()
    return _secure_html_headers(
        HTMLResponse(
            _register_html(error, full_name, email, csrf_token, nonce),
            status_code=status_code,
        ),
        nonce,
    )


@router.get("/me")
def get_current_user(user: dict = Depends(current_user)):
    return user


@router.post("/logout", status_code=204)
def end_session(authorization: str = Header(default="")):
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Authentification requise.")
    try:
        auth.logout(token)
    except auth.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/logout/browser", response_class=HTMLResponse)
def browser_logout_confirmation():
    return _secure_html_headers(HTMLResponse(_logout_html()))


@router.post("/logout/browser")
def browser_logout(request: Request, identity_session: str | None = Cookie(default=None, alias=auth.SESSION_COOKIE_NAME)):
    _check_same_origin(request)
    if identity_session:
        try:
            auth.logout(identity_session)
        except auth.AuthError:
            pass
    response = RedirectResponse(FRONTEND_URL, status_code=303)
    options = _session_cookie_options()
    response.delete_cookie(key=options["key"], path=options["path"], secure=options["secure"], httponly=True, samesite=options["samesite"])
    return response
