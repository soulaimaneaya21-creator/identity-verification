# Suivi d'avancement — PFA Identity Verification

Dernière mise à jour : 2026-11-25

## Diagnostic de départ

- Dépôt initial : `d06f0b2` (`Add Haar and YuNet face detection comparison on IDSpace dataset`).
- Évaluation des détecteurs : `experiments/manual_evaluation.csv`, annotations visuelles indicatives sur 12 images.
- Environnement : `.venv` Python 3.11; OpenCV, NumPy, FastAPI, Streamlit, ReportLab et Pytest disponibles.
- Modèle YuNet ONNX présent dans `models/`.
- Données : 12 images de documents; aucune paire carte-selfie et aucun selfie de validation.
- `main.py` est vide; aucun README initial.

## Phases

| Phase | Statut | État réel / preuve |
|---|---|---|
| 1. Sélection et extraction du portrait principal | TERMINÉ | Sélecteur conservateur YuNet dans `src/detection/primary_face_selector.py`. Sur 12 originaux, sélection de 9 portraits dont IoU ≥ 0,5 avec les annotations; 3 sorties indéterminées. Résultats et crops : `experiments/primary_face_selection_results.csv`, `data/processed/primary_face_crops/`. Heuristique limitée aux dispositions du dataset. |
| 2. Détection et extraction du selfie | TERMINÉ (prototype technique) | `src/detection/selfie_face_extractor.py` vérifie format, résolution, nombre de visages, taille, luminosité et netteté et extrait un crop avec points YuNet. 7 tests ciblent réussite, erreurs et contrôles. Aucun selfie réel n'est disponible pour calibration. |
| 3. Alignement et normalisation géométrique | TERMINÉ (prototype) | `src/recognition/face_alignment.py` aligne les cinq points YuNet sur un canevas 112×112. Aperçu avant/après créé dans `data/processed/alignment_preview/`. La disposition cible est un choix interne, pas encore validé pour le modèle de reconnaissance. |
| 4. DeepFace / embeddings | À VALIDER | Pas encore intégré. À choisir selon compatibilité, poids et temps CPU. |
| 5. Comparaison d'embeddings | À VALIDER | Pas implémentée. |
| 6. Dataset de paires | BLOQUÉ | Aucune paire carte-selfie avec consentement disponible; ne pas fabriquer de validation. |
| 7. Calibration du seuil | BLOQUÉ | Dépend de paires positives/négatives valides et séparées en ensembles indépendants. |
| 8. Moteur complet | À VALIDER | Dépend des phases de reconnaissance et d'un seuil justifié. |
| 9. API FastAPI | À VALIDER | Installée, aucun endpoint encore. |
| 10. Interface Streamlit | À VALIDER | Installée, aucune interface encore. |
| 11. Rapport PDF | À VALIDER | ReportLab installé, aucun générateur encore. |
| 12. Tests et validation globale | EN COURS | 26 tests écrits ou adaptés; lancer la suite complète après les phases courantes. Tests end-to-end/performance restent à faire. |
| 13. Sécurité et confidentialité | EN COURS | Crops de démonstration ignorés par Git; pas de stockage d'embeddings. Contrôles à poursuivre. |
| 14. Documentation technique | EN COURS | `PROGRESS.md` tenu à jour; README à créer. |
| 15. Rapport académique | À VALIDER | À rédiger à partir des fonctionnalités et mesures réellement établies. |
| 16. Soutenance | À VALIDER | À finaliser après résultats complets. |

## Décisions et limites

- YuNet reste détecteur principal; Haar est conservé pour les comparaisons.
- La sélection de portrait utilise position, taille relative et règle d'ambiguïté; en cas de doute, elle renvoie indéterminé.
- Les seuils de qualité du selfie (160 px de côté, 80 px de visage, luminosité 40–230, variance Laplacien 20) sont des valeurs provisoires configurables, pas des seuils validés expérimentalement.
- Les landmarks YuNet sont ordonnés selon OpenCV : œil droit, œil gauche, pointe du nez, commissure droite, commissure gauche. La normalisation géométrique n'est pas une probabilité de ressemblance.
- Les annotations de portrait sont visuelles et indicatives; les résultats ne constituent pas une validation statistique indépendante.
- Aucun seuil MATCH/NON-MATCH n'est annoncé avant un dataset de paires indépendant.
- Les crops générés et futures données biométriques restent ignorés par Git.
