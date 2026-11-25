# Choix provisoire du modèle de représentation

## Comparaison technique

| Modèle DeepFace | Dimension documentée par DeepFace | Coût d'exécution dans ce projet | Décision |
|---|---:|---|---|
| SFace | 128 | Implémentation ONNX Runtime, entrée 112×112; poids téléchargés de 36,9 MiB dans notre environnement. Mesuré sur CPU avec `benchmark_sface.py`. | Retenu pour le prototype à ressources limitées. |
| FaceNet | 128 | Modèle disponible dans DeepFace; son exécution n'a pas été mesurée ici. | Comparaison future si un environnement TensorFlow et un dataset de paires sont disponibles. |
| FaceNet512 | 512 | Vecteur plus grand; son exécution n'a pas été mesurée ici. | Non retenu pour le premier prototype. |
| ArcFace | Dépend de l'implémentation exportée | Modèle disponible dans DeepFace; exécution/poids non mesurés ici. | Candidat de comparaison ultérieure, pas une référence de vérité terrain. |
| VGG-Face | 4096 dans la documentation DeepFace | Vecteur beaucoup plus grand et modèle non mesuré ici. | Non retenu pour cette configuration CPU. |

DeepFace documente SFace dans son implémentation ONNX avec une entrée 112×112 et une sortie 128D. DeepFace accepte une image NumPy BGR et permet le mode `detector_backend="skip"`, utilisé ici puisque YuNet et notre alignement ont déjà traité le visage. Voir [le code SFace de DeepFace](https://github.com/serengil/deepface/blob/master/deepface/models/facial_recognition/onnx/SFace.py), [les arguments de représentation](https://github.com/serengil/deepface/blob/master/deepface/modules/representation.py) et [la liste des modèles DeepFace](https://github.com/serengil/deepface/blob/master/README.md).

## Installation choisie

DeepFace peut utiliser TensorFlow, PyTorch ou ONNX Runtime. Le projet utilise SFace via ONNX Runtime sans installer TensorFlow ni PyTorch. Installer `requirements.txt`, puis `requirements-recognition.txt`; ce dernier contient les dépendances requises par cette voie. Les poids restent dans `models/.deepface/weights/`, ignoré par Git.

## Mesure CPU locale

`experiments/sface_cpu_benchmark.csv` enregistre une mesure sur `inclined_01.jpg`, image documentaire synthétique : 128 dimensions, poids du modèle de 36,9 MiB, 670,91 ms au premier appel avec les poids déjà téléchargés, médiane chaude de 22,18 ms sur 10 appels, et environ 75,62 MiB de hausse du RSS du processus après chargement. Ces durées dépendent de la machine et de l'image; le RSS est la mémoire du processus, pas une mesure isolée du modèle.

## Limites

- Le choix SFace est fondé sur le déploiement CPU et le coût d'installation, pas sur une comparaison de précision sur des paires CNIE-selfie.
- Les mesures SFace du CSV sont une expérience technique avec un portrait d'un document synthétique; elles ne valident pas la vérification d'identité.
- Le vecteur est conservé en mémoire uniquement par l'appelant; ne pas le journaliser ni le persister.
- Le poids SFace est un artefact externe téléchargé par DeepFace; son origine et sa licence doivent être vérifiées pour toute redistribution.
