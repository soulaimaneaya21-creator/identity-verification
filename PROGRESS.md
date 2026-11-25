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
| 4. DeepFace / embeddings | TERMINÉ (intégration technique) | `src/recognition/embedding_extractor.py` utilise SFace via ONNX Runtime, stocke les poids dans `models/.deepface/` ignoré par Git, valide un embedding fini de 128 dimensions et ne persiste pas les vecteurs. Dépendances dans `requirements-recognition.txt`. Une inférence réelle a fonctionné sur un visage de document synthétique. Mesures : 670,91 ms premier appel (poids déjà présents), 22,18 ms médiane chaude, +75,62 MiB RSS; `experiments/sface_cpu_benchmark.csv`. Aucun test d'identité. |
| 5. Comparaison d'embeddings | TERMINÉ (métriques, sans décision) | `src/verification/embedding_comparison.py` calcule similarité/distance cosinus, distance euclidienne brute et euclidienne L2-normalisée. Tests numériques; pas de seuil ni de décision MATCH tant qu'il n'y a pas de paires valides. |
| 6. Dataset de paires | BLOQUÉ (protocole prêt) | `data/pairs/README.md` documente collecte, consentement et séparation par participant; modèle CSV vide présent. Aucun jeu de paires carte-selfie valide fourni. LFW n'est ni téléchargé ni employé : droits non confirmés et domaine différent. |
| 7. Calibration du seuil | BLOQUÉ (outil prêt, sans exécution) | `src/verification/calibration.py` et `experiments/calibrate_threshold.py` fournissent découpage par identité, EER/FAR/FRR, AUC et métriques au seuil. Aucun CSV de distances n'existe; aucun seuil ni résultat de calibration n'a été produit. |
| 8. Moteur complet | TERMINÉ (pipeline technique) | `src/verification/verification_engine.py` réunit détection, extraction, alignement, SFace et distances. Il retourne `INDETERMINATE` avec score quand tout réussit, car aucun seuil n'est calibré; retourne un code d'erreur ou d'ambiguïté séparé autrement. Tests d'intégration avec dépendance embeddings simulée; inférence SFace réelle vérifiée séparément sur un exemple synthétique. |
| 9. API FastAPI | TERMINÉ (prototype local) | `src/api/app.py`: `GET /health`, `POST /verify`, contrôle décodage et limite 10 MiB, fichiers fermés après lecture, traitement en mémoire et docs Swagger automatiques. Tests HTTP ASGI réussis. À lancer sur `127.0.0.1`. |
| 10. Interface Streamlit | TERMINÉ (prototype local) | `frontend/app.py`: chargement/aperçu, lancement du moteur, résultat/mesures sans probabilité et téléchargement PDF. Smoke test HTTP réussi sur le serveur lié à `127.0.0.1`; la démonstration complète avec téléversements réels n'est pas validée. |
| 11. Rapport PDF | TERMINÉ (générateur) | `src/utils/pdf_report.py` produit un résumé sans images ni embeddings, avec mesure, statut et seuil non calibré. Test PDF réussi; pas de rapport d'une paire réelle créé. |
| 12. Tests et validation globale | TERMINÉ (validation logicielle) | `52 passed`; `pip check` sans dépendance cassée. Smoke test Streamlit local et parcours API synthétique réussis. Les tests d'identité, biais et performance par paires restent bloqués sans données adaptées. Le téléversement navigateur n'a pas été validé avec des données représentatives. |
| 13. Sécurité et confidentialité | EN COURS | Traitement local, limites de taille, absence de stockage des embeddings, PDF sans images/biométrie et données expérimentales ignorées par Git. Une revue de sécurité indépendante est nécessaire avant tout déploiement. |
| 14. Documentation technique | TERMINÉ (première version) | `README.md`, `PROGRESS.md`, protocole de paires et notes SFace présents. À compléter avec la calibration quand les données existeront. |
| 15. Rapport académique | TERMINÉ (version de travail) | `reports/rapport_pfa_draft.md` couvre les 20 sections demandées sans fabriquer de résultats. La conversion DOCX a été tentée, mais aucun moteur LibreOffice/Word n'est accessible pour le contrôle visuel; seul le Markdown est conservé. Informations institutionnelles et annexes à compléter. |
| 16. Soutenance | TERMINÉ (support de travail) | `reports/soutenance_plan_et_questions.md` contient un plan de 12 minutes, une démonstration proposée et 24 questions/réponses. `reports/soutenance_output/soutenance_pfa_v3.pptx` contient 12 diapositives; contrôles structurels et géométriques réussis et PNG des 12 diapositives inspectés. Aucun rendu natif PowerPoint n'a été vérifié. |

## Décisions et limites

- YuNet reste détecteur principal; Haar est conservé pour les comparaisons.
- La sélection de portrait utilise position, taille relative et règle d'ambiguïté; en cas de doute, elle renvoie indéterminé.
- Les seuils de qualité du selfie (160 px de côté, 80 px de visage, luminosité 40–230, variance Laplacien 20) sont des valeurs provisoires configurables, pas des seuils validés expérimentalement.
- Les landmarks YuNet sont ordonnés selon OpenCV : œil droit, œil gauche, pointe du nez, commissure droite, commissure gauche. La normalisation géométrique n'est pas une probabilité de ressemblance.
- Les annotations de portrait sont visuelles et indicatives; les résultats ne constituent pas une validation statistique indépendante.
- SFace est choisi pour la voie ONNX CPU et la taille de son embedding; aucune comparaison de précision FaceNet/ArcFace/SFace sur des paires de personnes n'est possible avec les données présentes.
- LFW est référencé comme benchmark facial public, mais ses photos ne représentent pas des paires document-selfie; conditions d'utilisation des fichiers images non confirmées ici, il n'est pas téléchargé.
- L'API et Streamlit doivent être lancés sur `127.0.0.1`; ne pas exposer ce prototype au réseau.
- Aucun seuil MATCH/NON-MATCH n'est annoncé avant un dataset de paires indépendant.
- Les crops générés et futures données biométriques restent ignorés par Git.
- Le rapport et les diapositives sont des supports de travail : les métadonnées de l'établissement et les consignes de mise en forme institutionnelles n'étaient pas disponibles.
