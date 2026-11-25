# Identity Verification: ID Cards and Selfies

Prototype local de vérification faciale 1:1. Le système extrait un portrait d'un document, détecte le visage d'un selfie, aligne les cinq points YuNet et calcule une mesure SFace. Il ne certifie pas l'identité civile.

## Statut scientifique actuel

- YuNet est le détecteur principal; Haar Cascade reste disponible pour comparaison.
- L'évaluation détecteur sur 12 images est indicative et basée sur des annotations manuelles : voir `experiments/manual_evaluation.csv`.
- SFace produit des embeddings de 128 dimensions via ONNX Runtime CPU. Mesures techniques locales : `experiments/sface_cpu_benchmark.csv`.
- Le pipeline renvoie **INDETERMINATE** tant qu'un seuil n'a pas été calibré sur des paires carte-selfie adaptées.
- Aucune paire positive/négative consentie n'est disponible. Les seules images existantes sont des documents synthétiques/variés, pas des paires carte-selfie.
- Le prototype ne fait pas d'OCR, ne contrôle pas l'authenticité du document et ne vérifie pas la vivacité (liveness).

Voir [`PROGRESS.md`](PROGRESS.md) pour l'état détaillé de chaque phase.

## Installation sous Windows / PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-recognition.txt
```

DeepFace utilise SFace et ONNX Runtime, sans moteur TensorFlow ou PyTorch. Au premier calcul d'embedding, le poids SFace (environ 36,9 MiB) est téléchargé dans `models/.deepface/weights/`. Ce dossier est ignoré par Git. Le téléchargement nécessite un accès réseau; ensuite l'inférence se fait localement.

Si PowerShell interdit l'activation, appelle directement les exécutables de `.venv`, par exemple `\.venv\Scripts\python.exe -m pytest -q`.

## Lancer l'interface locale

```powershell
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

Ouvre l'adresse locale indiquée par Streamlit. L'interface accepte une image de carte et un selfie, montre les deux aperçus, lance le pipeline et permet de télécharger un rapport PDF. Les fichiers ne sont pas écrits par l'application. Streamlit garde les téléversements en mémoire pendant la session; fermer la session libère ce contexte.

## Lancer l'API locale

```powershell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/verify` avec deux fichiers multipart nommés `card` et `selfie` (10 MiB maximum chacun)
- Documentation interactive : `http://127.0.0.1:8000/docs`

L'API traite les images en mémoire et ferme les fichiers téléversés. Le serveur doit rester lié à `127.0.0.1` pour ce prototype local.

## Tests et expériences

```powershell
python -m pytest -q
python compare_dataset.py
python visualize_dataset_comparison.py
python experiments/run_primary_face_selection.py
python experiments/visualize_face_alignment.py
python experiments/benchmark_sface.py
```

La calibration n'est volontairement pas exécutable sans un fichier autorisé et documenté : `data/pairs/embedding_distances.csv`. Le format et le protocole sont décrits dans `data/pairs/README.md`; le modèle vide est `data/pairs/pairs_manifest_template.csv`. Les sorties de calibration ne sont jamais inventées.

## Architecture

```mermaid
flowchart LR
    U[Carte + selfie] --> P[Validation / qualité]
    P --> D[YuNet + sélection du portrait]
    D --> A[Alignement 5 points]
    A --> E[SFace / ONNX Runtime]
    E --> C[Distances et similarité]
    C --> I[INDETERMINATE tant que seuil non calibré]
    I --> API[FastAPI]
    I --> UI[Streamlit]
    UI --> PDF[Rapport PDF sans images ni embeddings]
```

Modules principaux :

- `src/detection/face_detector_yunet.py` et `primary_face_selector.py`
- `src/detection/selfie_face_extractor.py`
- `src/recognition/face_alignment.py` et `embedding_extractor.py`
- `src/verification/embedding_comparison.py`, `calibration.py`, `verification_engine.py`
- `src/api/app.py`, `frontend/app.py`, `src/utils/pdf_report.py`

## Données et confidentialité

- `data/raw/` contient les images d'expérimentation déjà présentes.
- `data/processed/primary_face_crops/` et `data/processed/alignment_preview/` sont locaux et ignorés par Git.
- `models/.deepface/` contient le poids externe SFace et est ignoré par Git.
- Les CSV dans `data/pairs/` sont ignorés sauf le modèle vide.
- Ne pas versionner de vrais documents, selfies, noms, identifiants, embeddings ou tables de correspondance.
- Le PDF contient des mesures et limites techniques, sans intégrer les images.

## Références techniques

- [Documentation OpenCV FaceDetectorYN : format des 5 points](https://docs.opencv.org/4.13.0/javadoc/org/opencv/objdetect/FaceDetectorYN.html)
- [DeepFace : modèles, représentation et métriques](https://github.com/serengil/deepface/blob/master/README.md)
- [DeepFace SFace/ONNX : entrée 112×112 et sortie 128D](https://github.com/serengil/deepface/blob/master/deepface/models/facial_recognition/onnx/SFace.py)
