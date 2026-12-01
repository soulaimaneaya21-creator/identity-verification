# Identity Verification ID Cards and Selfies

## Rapport de projet de fin d'année

**Version de travail — 25 novembre 2026**
**Établissement, filière, encadrant et auteure : à compléter selon les consignes de l'établissement.**

## Résumé

Ce projet étudie un prototype local de vérification faciale 1:1 entre le portrait visible sur un document d'identité et un selfie. Le système combine une détection YuNet, une sélection prudente du portrait principal, l'extraction et l'alignement des visages, un embedding SFace, puis une comparaison cosinus. Une API FastAPI, une interface Streamlit et un générateur PDF complètent le prototype.

L'évaluation visuelle existante porte sur 12 images documentaires synthétiques, et non sur des paires carte-selfie de personnes identifiées. À IoU ≥ 0,5, elle rapporte pour Haar Cascade 18 TP, 23 FP et 2 FN, et pour YuNet 17 TP, 4 FP et 3 FN. Les F1 observés sont respectivement 59,0 % et 82,9 %. Le temps SFace mesuré à chaud est de 22,18 ms médianes, sur CPU, après chargement des poids. Ces observations caractérisent le prototype et le petit jeu documentaire; elles n'établissent pas sa précision d'identification.

Aucun dataset de paires valide n'étant disponible, le seuil de décision n'a pas été calibré. Le moteur renvoie donc `INDETERMINATE` lorsque le calcul du score aboutit. Le prototype ne certifie ni l'authenticité du document ni la présence en direct de la personne.

**Mots-clés :** détection faciale, YuNet, Haar Cascade, SFace, embedding, vérification 1:1, confidentialité.

## 1. Introduction générale

Les démarches numériques peuvent demander de vérifier que le selfie soumis correspond au portrait d'un document présenté. Un tel contrôle combine plusieurs problèmes : localiser le bon portrait sur un document, contrôler la qualité du selfie, rendre les deux visages comparables et interpréter une mesure de similarité. L'objectif de ce PFA est de construire un prototype local qui rende ces étapes visibles et testables, tout en séparant une démonstration informatique d'une validation d'identité.

Le travail a d'abord comparé Haar Cascade et YuNet sur un dataset documentaire de 12 images. Il a ensuite ajouté une chaîne technique autour du choix de portrait, du selfie, de l'alignement et de SFace. Les résultats numériques de détection sont conservés dans `experiments/manual_evaluation.csv`; le code, les tests et les mesures sont recensés dans `PROGRESS.md`.

## 2. Contexte et problématique

Une carte peut contenir plusieurs éléments ressemblant à un visage, dont un portrait principal et un petit portrait secondaire. Un détecteur peut manquer un portrait, fournir plusieurs boîtes pour une même personne ou réagir à des motifs. Le comptage brut des détections ne suffit donc pas : chaque boîte doit être appariée à une vérité terrain selon une règle géométrique, puis comptée comme vrai positif, faux positif ou faux négatif.

La question centrale est : comment construire et mesurer une chaîne locale de comparaison faciale sans transformer un score numérique en certitude non justifiée ? La difficulté scientifique majeure est l'absence de paires positives et négatives carte-selfie annotées et consenties. Sans elles, aucun seuil de décision propre à ce scénario ne peut être défendu.

## 3. Objectifs

Le projet vise à comparer deux détecteurs sur les documents disponibles, sélectionner le portrait principal avec une sortie indéterminée en cas de doute, contrôler et extraire un visage de selfie, aligner les visages, produire et comparer des embeddings, proposer une API et une interface locale, et documenter les limites de confidentialité et de validité.

Le prototype technique fonctionne sur les entrées prises en charge. La décision MATCH/NON-MATCH reste volontairement suspendue à une calibration indépendante.

## 4. État de l'art

Haar Cascade est une méthode classique fondée sur des caractéristiques rectangulaires de type Haar et un classifieur en cascade. Elle reste légère et simple à déployer, mais peut générer des détections multiples sur des motifs de documents.

YuNet est un détecteur neuronal léger exposé par OpenCV. Dans ce projet, il retourne des boîtes et des points faciaux, utiles à l'extraction et à l'alignement. Un détecteur répond à la question « où se trouvent des visages plausibles ? »; un modèle de reconnaissance transforme un visage déjà localisé en représentation numérique. Ces deux tâches ne doivent pas être confondues.

DeepFace fournit une interface commune à plusieurs modèles de représentation. Le prototype utilise SFace via ONNX Runtime. Ce choix tient à l'intégration CPU, aux poids mesurés de 36,9 MiB dans l'environnement et à un vecteur de 128 dimensions. Les autres modèles cités dans les notes n'ont pas été évalués sur des paires du projet; aucune supériorité de précision n'est revendiquée.

## 5. Fondements théoriques

### 5.1 Détection et boîtes englobantes

Une boîte est représentée par `(x, y, width, height)` en pixels de l'image. Pour une boîte prédite (B_p) et une référence (B_r), l'intersection sur union vaut :

\[
IoU(B_p,B_r)=\frac{|B_p\cap B_r|}{|B_p\cup B_r|}.
\]

Une détection est appariée à une seule référence si son IoU atteint le seuil retenu de 0,5. Une référence ne peut être associée qu'une fois; les détections supplémentaires sur cette référence deviennent des faux positifs. Toute référence non appariée est un faux négatif.

### 5.2 Mesures de détection

\[
Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN},\quad F1=2\frac{Precision\cdot Recall}{Precision+Recall}.
\]

La précision pénalise les fausses alarmes; le rappel pénalise les visages manqués. Le F1 combine ces deux mesures sans mesurer la qualité de vérification d'identité.

### 5.3 Embeddings et similarité

Un embedding est un vecteur numérique calculé à partir d'un visage aligné. La similarité cosinus entre (u) et (v) est \((u\cdot v)/(\|u\|\|v\|)\). Elle exprime une proximité géométrique dans l'espace du modèle. Elle n'est pas une probabilité que les deux images représentent la même personne.

## 6. Technologies étudiées

Le système utilise Python, OpenCV, NumPy, DeepFace/SFace, ONNX Runtime, FastAPI, Streamlit et Pytest. Le détecteur YuNet fournit les points nécessaires à l'alignement; SFace calcule les embeddings; l'API et l'interface appellent le moteur de vérification.

Dans la mesure CPU consignée, SFace produit 128 dimensions. Le premier appel après téléchargement des poids mesuré a pris 670,91 ms; après deux échauffements, la médiane de dix appels était de 22,18 ms, la moyenne de 22,31 ms et le 95e percentile de 25,92 ms. Le RSS du processus a augmenté d'environ 75,62 MiB après chargement. Il s'agit d'une mesure sur une image documentaire synthétique et d'un environnement donné, non d'un benchmark comparatif de modèles.

## 7. Conception et architecture

La chaîne logicielle est organisée en modules : `src/detection` pour la sélection du portrait et le contrôle du selfie, `src/recognition` pour l'alignement et SFace, `src/verification` pour la comparaison, le calibrage et l'orchestration, `src/api` pour FastAPI et l'authentification locale, `frontend` pour Streamlit.

Le pipeline prend une image documentaire et un selfie. Il valide les images, sélectionne un portrait, détecte un seul visage selfie exploitable, aligne les visages, calcule deux embeddings, puis retourne une mesure. Tant qu'aucun seuil calibré n'est configuré, le résultat est `INDETERMINATE`.

## 8. Dataset et préparation

Le dataset actuel comporte 12 images de documents synthétiques réparties entre conditions normales, inclinées et difficiles. Il est adapté à une exploration de détection de visages sur documents et à des essais de sélection de portrait. Il ne contient pas les paires de référence d'identité nécessaires à une expérience de vérification 1:1.

Le protocole futur est documenté dans `data/pairs/README.md`. Il prévoit le consentement, des classes de paires positives et négatives, ainsi qu'une séparation par sujet pour limiter la fuite d'identités entre calibration et test. Le manifeste modèle est `data/pairs/pairs_manifest_template.csv`; il est vide. Aucune métrique de seuil n'a donc été calculée.

## 9. Implémentation des détecteurs

Haar Cascade et YuNet sont appliqués aux 12 originaux. Les temps mesurés sont reportés dans les fichiers d'expérience. Les annotations sont des annotations visuelles indicatives. La comparaison associe les boîtes avec IoU ≥ 0,5 et compte les doublons comme faux positifs. Le petit effectif et l'annotation manuelle limitent la généralisation.

## 10. Évaluation expérimentale des détecteurs

| Détecteur | TP | FP | FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Haar Cascade | 18 | 23 | 2 | 43,9 % | 90,0 % | 59,0 % |
| YuNet | 17 | 4 | 3 | 81,0 % | 85,0 % | 82,9 % |

Dans cet échantillon, Haar obtient le rappel le plus élevé, tandis que YuNet réduit fortement les faux positifs et obtient le meilleur F1. Les proportions ne sont pas des estimations robustes sur la population générale. Une seule image particulièrement coûteuse (normal_03) influence fortement les temps moyens.

## 11. Extraction et sélection des visages

Le sélecteur de portrait utilise la position, la taille relative et une marge d'ambiguïté. Sur les 12 images, neuf portraits principaux ont été sélectionnés avec un IoU d'au moins 0,5 par rapport aux annotations visuelles du projet; trois résultats restent indéterminés. Cette règle est conçue pour la disposition de ce petit dataset et ne se généralise pas automatiquement à tous les formats de documents.

L'extracteur selfie vérifie la validité, la résolution, le nombre de visages, la taille du visage, la luminosité et le flou. Les valeurs initiales (image de 160 px minimum, visage de 80 px, luminosité moyenne entre 40 et 230 et variance Laplacienne de 20) sont configurables et provisoires; elles ne sont pas des limites médicales ou biométriques calibrées.

## 12. Alignement facial

Les cinq points YuNet sont associés aux deux yeux, à la pointe du nez et aux deux commissures des lèvres. Une transformation géométrique aligne les points sur un canevas de 112 × 112 pixels, format utilisé par l'intégration SFace choisie. Un aperçu avant/après est produit à partir d'un visage documentaire synthétique. L'alignement standardise la géométrie; il ne garantit pas que deux visages soient comparables dans toutes les conditions.

## 13. Extraction des embeddings

`src/recognition/embedding_extractor.py` appelle DeepFace avec SFace/ONNX Runtime après alignement, sans redétection. Le module vérifie la forme, le type, la dimension et la finitude des valeurs. Le vecteur reste en mémoire pour la comparaison et n'est pas écrit dans un fichier.

Le choix SFace est opérationnel. Les poids du modèle sont conservés dans un répertoire local ignoré par Git. FaceNet, FaceNet512, ArcFace et VGG-Face ne sont pas comparés en précision car les données de vérification manquent.

## 14. Comparaison faciale et calibration

Le module de comparaison expose la similarité cosinus, la distance cosinus, la distance euclidienne brute et la distance euclidienne après normalisation L2. Les tests vérifient les dimensions, valeurs invalides et calculs attendus.

La calibration devrait calculer les taux FAR et FRR, la courbe ROC, l'AUC, l'EER, ainsi que la précision, le rappel et le F1 à un seuil choisi sur l'ensemble de calibration. Le découpage est réalisé par sujet. En l'absence de données, le script s'arrête sans produire de seuil. Les statuts `MATCH`, `NON-MATCH` et `INDETERMINATE` sont prévus au niveau du moteur, mais les deux décisions binaires ne sont pas activées par un seuil inventé.

## 15. Application, API et rapport

L'API locale fournit `GET /health` et `POST /verify`. Elle valide les images téléversées, limite leur taille à 10 MiB, les traite en mémoire et ferme les fichiers. La documentation interactive est fournie par FastAPI.

L'interface Streamlit en français permet de sélectionner et prévisualiser les fichiers, déclencher le calcul et télécharger un rapport. Le score reste décrit comme une mesure, jamais comme une probabilité. Le PDF contient un identifiant technique temporaire, la date, le statut, le modèle, les distances et les éventuelles erreurs, sans inclure les visages ni les embeddings.

Le smoke test local a confirmé la disponibilité HTTP de Streamlit sur `127.0.0.1`; l'écran a été rendu et inspecté. Le parcours de téléversement en navigateur n'a pas été validé de bout en bout avec des données représentatives.

## 16. Tests et résultats

La suite Pytest compte 52 tests réussis; `pip check` n'a signalé aucune dépendance cassée. Les tests couvrent la sélection du portrait, l'extracteur selfie, l'alignement, l'extraction SFace avec doubles, les métriques d'embedding, la calibration, le moteur, les routes API et le PDF. Une exécution technique réelle SFace et un appel API de bout en bout sur des exemples synthétiques ont abouti à un score avec statut indéterminé.

Ces tests établissent des propriétés logicielles et un chemin d'exécution. Ils ne constituent ni un test d'exactitude d'identité, ni une étude de biais, ni une validation externe.

## 17. Sécurité et confidentialité

Le prototype est conçu pour un traitement local et le lancement doit rester lié à `127.0.0.1`. Les fichiers passent en mémoire et le PDF ne contient pas d'image. Les embeddings ne sont pas persistés par le moteur. Les fichiers de données expérimentales sensibles et les poids du modèle sont exclus de Git par règles d'ignorance.

Le système ne vérifie pas les caractéristiques de sécurité d'un document, sa validité administrative, les attaques de présentation ou la vivacité. La chaîne de traitement locale ne constitue pas une certification de sécurité; une revue supplémentaire serait nécessaire avant toute utilisation réelle.

## 18. Limites et perspectives

Les limites majeures sont l'échantillon de 12 documents synthétiques, l'annotation visuelle indicative, l'absence de paires carte-selfie avec identité de référence, l'absence de seuil calibré, les heuristiques propres à la mise en page, l'absence d'analyse de biais et l'évaluation limitée de l'interface. Le classement des détecteurs porte seulement sur la localisation de visages sur ces documents.

Les prochaines étapes scientifiques sont de constituer un dataset consenti et équilibré, documenter les conditions de capture, verrouiller un protocole sujet-disjoint, calibrer le seuil, tester sur un jeu indépendant, analyser les erreurs et les sous-groupes, puis examiner la robustesse et les obligations réglementaires. Aucune décision de production ne doit être prise sur les mesures actuelles.

## 19. Conclusion générale

Le PFA a produit un prototype modulaire qui relie sélection de portrait, contrôle selfie, alignement, SFace, comparaison numérique, API locale et interface avec inscription et connexion. Dans l'évaluation documentaire actuelle, YuNet présente le meilleur compromis observé, principalement grâce à moins de faux positifs et au meilleur F1, tandis que Haar garde un rappel légèrement supérieur.

La contribution la plus importante est la séparation entre fonctionnement technique et preuve d'identité. Sans un jeu de paires carte-selfie représentatif et consenti, l'équipe ne peut justifier de seuil MATCH/NON-MATCH. Le prototype doit donc demeurer expérimental et retourner `INDETERMINATE` pour la comparaison faciale.

## Références techniques

- OpenCV, documentation `FaceDetectorYN` : https://docs.opencv.org/4.13.0/javadoc/org/opencv/objdetect/FaceDetectorYN.html
- DeepFace, dépôt et modèles pris en charge : https://github.com/serengil/deepface
- DeepFace, implémentation ONNX SFace : https://github.com/serengil/deepface/blob/master/deepface/models/facial_recognition/onnx/SFace.py
- DeepFace, module de représentation : https://github.com/serengil/deepface/blob/master/deepface/modules/representation.py

## Annexes à finaliser

Avant dépôt universitaire, compléter les informations institutionnelles et ajouter les figures réellement produites par le projet (comparaisons visuelles, exemples d'alignement, captures de l'interface), les consignes bibliographiques de l'établissement et toute annexe exigée. Les figures ne doivent pas révéler d'informations personnelles.
