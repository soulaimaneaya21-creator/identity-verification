# Suivi d'avancement — PFA Identity Verification

Dernière mise à jour : 2026-11-25

## Diagnostic initial

- Dépôt Git de départ : `d06f0b2` (`Add Haar and YuNet face detection comparison on IDSpace dataset`).
- Évaluation existante : `experiments/manual_evaluation.csv`, annotations visuelles indicatives sur 12 images.
- Environnement : `.venv` Python 3.11; OpenCV, NumPy, FastAPI, Streamlit, ReportLab et Pytest disponibles.
- YuNet ONNX présent dans `models/`.
- Données : 12 images de documents, sans paires carte-selfie ni selfies de validation.
- `main.py` est vide et aucun README n'existait au démarrage.

## État des phases

| Phase | Statut | État réel / preuve |
|---|---|---|
| 1. Sélection et extraction du portrait principal | TERMINÉ | `src/detection/primary_face_selector.py`, `experiments/run_primary_face_selection.py`; validé sur les 12 originaux. 9 visages principaux sélectionnés avec IoU ≥ 0,5 par rapport aux annotations; 3 retours indéterminés (YuNet n'a pas fourni de portrait principal fiable). 9 crops locaux dans `data/processed/primary_face_crops/`; tableau dans `experiments/primary_face_selection_results.csv`. Heuristique spécifique aux dispositions observées, pas généralisable sans validation élargie. |
| 2. Détection et extraction du selfie | À VALIDER | Aucun jeu de selfies de validation fourni. |
| 3. Alignement et normalisation | À VALIDER | À développer après validation de l'extraction; points YuNet disponibles. |
| 4. DeepFace / embeddings | À VALIDER | Pas installé ni implémenté. |
| 5. Comparaison d'embeddings | À VALIDER | Pas implémentée. |
| 6. Dataset de paires | BLOQUÉ | Aucune paire carte-selfie avec consentement disponible; ne pas fabriquer de validation. |
| 7. Calibration du seuil | BLOQUÉ | Dépend d'un dataset de paires positif/négatif valide. |
| 8. Moteur complet | À VALIDER | Dépend des phases de reconnaissance et d'un seuil étayé. |
| 9. API FastAPI | À VALIDER | FastAPI installé, aucun endpoint du projet. |
| 10. Interface Streamlit | À VALIDER | Streamlit installé, aucun écran du projet. |
| 11. Rapport PDF | À VALIDER | ReportLab installé, aucun générateur du projet. |
| 12. Tests et validation globale | EN COURS | 15 tests Pytest passent. Tests historiques convertis en assertions non interactives basées sur le dataset présent. Tests de bout en bout et performance restent à faire. |
| 13. Sécurité et confidentialité | EN COURS | Crops générés ignorés par Git; pas de stockage d'embeddings; contrôles et documentation à poursuivre. |
| 14. Documentation technique | EN COURS | Ce fichier suit les phases; README à créer. |
| 15. Rapport académique | À VALIDER | À rédiger à partir des fonctionnalités et résultats effectivement établis. |
| 16. Soutenance | À VALIDER | À finaliser après résultats complets. |

## Décisions et limites

- YuNet est conservé comme détecteur principal et Haar comme référence expérimentale.
- La sélection utilise la position, la taille relative et une règle d'ambiguïté; elle ne choisit pas le plus grand visage sans contrôle.
- Pour ce dataset, le portrait attendu est dans la moitié gauche. Les images qui ne respectent pas cette hypothèse ou n'offrent pas de candidat assez grand sont déclarées indéterminées.
- Les trois images indéterminées sont `inclined_02.jpg`, `normal_01.jpg` et `normal_03.jpg`.
- Les annotations manuelles sont indicatives; le résultat 9/9 accepté n'est pas une validation statistique indépendante.
- Aucun seuil de vérification faciale ne sera annoncé avant d'avoir un jeu de paires indépendant.
- Ne pas inclure dans Git les images extraites ou embeddings biométriques.
