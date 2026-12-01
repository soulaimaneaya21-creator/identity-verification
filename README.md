# Identity Verification: ID Cards and Selfies

Prototype local de vérification faciale 1:1. L'application compare un portrait extrait d'un document et un selfie avec YuNet et SFace. Elle ne certifie pas une identité civile.

## Limites scientifiques

- YuNet détecte les visages; SFace produit des embeddings de 128 dimensions et une distance cosinus.
- Le moteur reste **INDETERMINATE** tant qu'un seuil n'a pas été calibré sur des paires carte-selfie consenties et adaptées.
- Aucune paire positive/négative valide n'est disponible. Aucun seuil de décision n'est donc annoncé.
- Le prototype n'effectue ni OCR, ni contrôle d'authenticité du document, ni détection de vivacité.
- Un score de similarité n'est ni une probabilité ni une preuve d'identité.

## Installation Windows / PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-recognition.txt
```

DeepFace utilise SFace et ONNX Runtime, sans TensorFlow ni PyTorch. Au premier calcul, le poids SFace est téléchargé dans `models/.deepface/weights/`, ignoré par Git.

## Configuration de l'authentification

Les comptes sont stockés dans `data/identity_users.sqlite3`. Les mots de passe sont dérivés avec `hashlib.scrypt`; la base conserve un sel aléatoire et le résultat haché, jamais le mot de passe. Le navigateur reçoit un cookie de session signé `HttpOnly`, `SameSite=Lax`, valable 12 heures et révoqué à la déconnexion. La page de connexion protège le formulaire avec un jeton CSRF et vérifie son origine. L'API vérifie aussi l'origine de toute requête `/verify` authentifiée par cookie; les clients Bearer ne dépendent pas des en-têtes d'origine navigateur. Activez `IDENTITY_COOKIE_SECURE=true` derrière HTTPS; la valeur locale reste `false` pour fonctionner sur `127.0.0.1` en HTTP.

Dans le terminal PowerShell qui lancera l'API, configurez un secret aléatoire d'au moins 32 caractères et gardez la même valeur lors des redémarrages :

```powershell
$env:IDENTITY_AUTH_SECRET_KEY = (python -c "import secrets; print(secrets.token_urlsafe(48))")
$env:IDENTITY_AUTH_SECRET_KEY
```

Conservez la valeur affichée et réutilisez-la pour les prochains démarrages de l'API. L'authentification est une base locale de démonstration. Elle ne comprend pas de réinitialisation de mot de passe, de vérification d'e-mail ni de limitation de tentatives; ne l'exposez pas à Internet.

## Démarrage

Lancez l'API dans le premier terminal, depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Dans un second terminal, lancez l'interface :

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py --server.address 127.0.0.1 --server.maxUploadSize 10 --browser.gatherUsageStats false
```

Ouvrez `http://127.0.0.1:8501`. Sans session valide, l'application ouvre directement la page de connexion FastAPI; le lien « S'inscrire » ouvre le formulaire d'inscription sécurisé. Après création du compte, une session `HttpOnly` est créée et l'utilisateur arrive directement sur Accueil. Une connexion réussie ouvre aussi Accueil, où l'on peut importer le document et le selfie. Le cookie restaure la session après actualisation; déconnectez-vous avant de quitter un appareil partagé. Gardez la même valeur `IDENTITY_AUTH_SECRET_KEY` entre les redémarrages de l'API : la changer invalide les cookies de session déjà émis. Les images sont envoyées à l'API locale seulement après consentement, traitées en mémoire et ne sont pas conservées comme historique. Après le calcul, l'interface retire au mieux les fichiers du gestionnaire d'upload; les aperçus sont effacés lorsque l'utilisateur quitte l'écran de vérification ou à la prochaine ouverture de l'application après déconnexion. Python ne garantit pas l'effacement sécurisé de la mémoire.

L'API fournit `GET /health`, `POST /auth/register`, `POST /auth/login`, les formulaires navigateur `GET/POST /auth/login/browser` et `GET/POST /auth/register/browser`, `GET /auth/me`, la déconnexion Bearer `POST /auth/logout`, la déconnexion navigateur `GET/POST /auth/logout/browser` et `POST /verify`. La route `/verify` accepte un jeton Bearer ou le cookie navigateur. Elle valide JPEG/PNG, 10 MiB et 20 mégapixels maximum, puis renvoie des mesures et des recadrages JPEG temporaires. Documentation interactive : `http://127.0.0.1:8000/docs`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Pour les expériences documentées, consultez les scripts de `experiments/`. La calibration ne doit pas être exécutée sans un jeu de paires autorisé; son protocole est décrit dans `data/pairs/README.md`.

## Architecture

```mermaid
flowchart LR
    U[Streamlit: accueil et parcours] --> A[API FastAPI: auth SQLite]
    U -->|cookie HttpOnly + consentement| V[POST /verify]
    V --> D[YuNet: sélection / détection]
    D --> L[Alignement des 5 points]
    L --> S[SFace / ONNX Runtime]
    S --> C[Distances cosinus]
    C --> I[INDETERMINATE sans seuil calibré]
```

Modules principaux :

- `src/api/auth.py` et `auth_routes.py` : comptes SQLite, hachage scrypt et sessions révocables.
- `src/api/app.py` : API locale, contrôle des uploads et route de vérification protégée.
- `src/detection/` et `src/recognition/` : détection, sélection, alignement et embeddings.
- `src/verification/` : comparaison, calibration et orchestration du moteur.
- `frontend/app.py` : inscription, connexion, espace utilisateur et parcours guidé Streamlit.

## Données et confidentialité

- `data/raw/` contient le jeu expérimental déjà présent; ne le remplacez pas par de vrais documents sans consentement.
- `data/identity_users.sqlite3` contient les comptes et sessions locales et est ignorée par Git.
- `models/.deepface/` contient des poids téléchargés et est ignoré par Git.
- Ne versionnez pas de cartes, selfies, noms, identifiants, embeddings ou bases utilisateur.

## Comparaison de référence

VisionKYC sépare une interface Streamlit, des modules d'OCR EasyOCR, une comparaison faciale DeepFace et des accès MySQL. Son implémentation sauvegarde des crops/intermédiaires et repose sur Haar; l'application principale utilise déjà une architecture modulaire avec FastAPI, YuNet, SFace/ONNX, évaluation de qualité, alignement et calibration prudente. L'architecture KYC complète de VisionKYC n'a pas été copiée : l'OCR des identifiants, l'âge, le registre MySQL et les décisions binaires ne sont pas justifiés par les données ou le périmètre de ce prototype. Le motif conservé est le parcours clair document → selfie → analyse → résultat.

La vidéo IDAssure fournie n'a pas pu être chargée pour inspection visuelle. Une fiche projet accessible décrit document/selfie, comparaison faciale, OCR et résultat, mais ne permet pas de confirmer les détails des écrans ou animations de la vidéo.

## Plan proposé pour un OCR futur

Aucun moteur OCR n'est intégré à cette version. Le dépôt contient des images d'essai pour la comparaison faciale, mais aucun spécimen de CNIE ni de description validée de la version ou de la disposition ciblée. Il faut donc confirmer le type de document, ses faces et les champs attendus avant de définir un parseur; les champs Aadhaar/PAN d'IDAssure ne sont pas transposables.

EasyOCR et PaddleOCR sont deux candidats de prototype : leurs dépôts/documentations officiels indiquent la prise en charge de l'arabe, et la documentation PaddleOCR répertorie aussi le français. Ces indications de langues ne prouvent pas la qualité sur une CNIE ni la combinaison de langues voulue. EasyOCR expose lignes, boîtes et confiances; sa documentation signale des dépendances PyTorch à installer séparément sous Windows. PaddleOCR expose également les résultats de reconnaissance et différentes versions de modèles. Aucun n'est retenu sans test comparatif sur des images autorisées et représentatives. [EasyOCR](https://github.com/JaidedAI/EasyOCR), [langues et modèles PaddleOCR](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html).

Étapes recommandées : (1) obtenir une spécification de document et des images consenties, expurgées et représentatives de chaque face/version; (2) mesurer EasyOCR et PaddleOCR sur les mêmes zones, en arabe et en caractères latins si la spécification les prévoit; (3) conserver les boîtes, textes et confiances dans un résultat OCR temporaire; (4) ajouter un parseur versionné qui normalise espaces, chiffres et sens droite-à-gauche puis extrait uniquement les champs confirmés; (5) évaluer CER/WER et exactitude par champ, puis afficher les valeurs pour confirmation humaine. Ne pas calculer d'âge, vérifier l'authenticité ou prendre une décision d'identité à partir de l'OCR seul. Cette phase ne nécessite ni nouvelle dépendance ni stockage d'images.

## Références

- [OpenCV FaceDetectorYN](https://docs.opencv.org/4.13.0/javadoc/org/opencv/objdetect/FaceDetectorYN.html)
- [DeepFace](https://github.com/serengil/deepface/blob/master/README.md)
