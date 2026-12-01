# Préparation de la soutenance

## Plan oral de 12 minutes

| Temps | Partie | Message à faire passer |
|---|---|---|
| 0:00–0:45 | Sujet et contexte | Comparer un portrait documentaire et un selfie est une chaîne de perception et de décision. |
| 0:45–1:45 | Problématique et objectifs | Le système doit localiser le bon visage puis mesurer une proximité sans confondre score et probabilité. |
| 1:45–2:45 | Dataset et protocole | 12 documents synthétiques servent à étudier la détection; aucune paire identitaire n'est disponible. |
| 2:45–4:00 | Haar Cascade et YuNet | IoU ≥ 0,5 apparie une détection à une annotation; un doublon compte comme faux positif. |
| 4:00–5:00 | Résultats détection | Présenter TP/FP/FN, précision, rappel, F1 et l'influence d'une image coûteuse. |
| 5:00–6:30 | Pipeline de traitement | Sélection du portrait, contrôle selfie, alignement cinq points, embedding SFace, distance cosinus. |
| 6:30–7:30 | Prototype logiciel | Démontrer brièvement l'inscription, l'interface locale, l'API protégée et le parcours de vérification. |
| 7:30–8:30 | Performance et tests | 52 tests, mesures CPU SFace et limites de généralisation. |
| 8:30–10:00 | Résultats et limites | Le prototype technique marche; le seuil d'identité n'est pas calibré. |
| 10:00–11:15 | Confidentialité et risques | Traitement local, pas de persistance des embeddings, pas de vérification de vivacité ou authenticité. |
| 11:15–12:00 | Conclusion et perspectives | YuNet est le meilleur choix provisoire pour la détection de ce dataset; collecte consentie puis calibration indépendante. |

## Démonstration proposée

1. Lancer l'application liée uniquement à `127.0.0.1`.
2. Montrer les contrôles d'entrée et l'avertissement sur le seuil non calibré.
3. Avec des images synthétiques de démonstration autorisées, montrer les résultats techniques et le statut `INDETERMINATE`.
4. Expliquer les mesures affichées et rappeler qu'aucune décision d'identité n'est possible sans seuil calibré.
5. Préciser que cette démonstration valide le flux logiciel, pas l'identité.

## Questions possibles du jury et réponses

### 1. Quelle différence faites-vous entre détection et reconnaissance faciale ?
La détection localise une ou plusieurs régions faciales dans une image et peut retourner des coordonnées et des points caractéristiques. La reconnaissance construit une représentation numérique destinée à comparer des visages. YuNet et Haar répondent ici à la première tâche; SFace fournit l'embedding pour la seconde.

### 2. Pourquoi comparer Haar Cascade et YuNet ?
Haar Cascade est une référence classique, légère et déjà intégrée au projet. YuNet est une méthode neuronale moderne disponible dans OpenCV et retourne également des landmarks. Les deux ont été mesurés sur les mêmes 12 images pour comparer leurs erreurs et leurs temps dans ce cadre précis.

### 3. Comment avez-vous décidé qu'une détection correspond à un visage annoté ?
Nous avons utilisé l'IoU entre boîte prédite et boîte de référence avec un seuil de 0,5. L'appariement est un-à-un : une détection ne peut pas valider plusieurs références et un doublon sur le même visage reste un faux positif.

### 4. Pourquoi YuNet est-il retenu provisoirement ?
Sur le CSV actuel, YuNet obtient 17 TP, 4 FP et 3 FN, soit environ 81,0 % de précision, 85,0 % de rappel et 82,9 % de F1. Haar obtient 18 TP, 23 FP et 2 FN. YuNet produit moins de faux positifs et un meilleur F1 sur cet échantillon, mais Haar conserve un rappel légèrement supérieur.

### 5. Les résultats prouvent-ils que YuNet est meilleur en général ?
Non. Ils concernent seulement 12 documents synthétiques et des annotations visuelles manuelles. Il faudrait un échantillon plus diversifié, annoté indépendamment, puis un protocole de test séparé pour généraliser.

### 6. Pourquoi compter les détections doubles comme faux positifs ?
Parce que chaque visage de référence ne peut être associé qu'une fois. Une boîte supplémentaire ne correspond à aucune nouvelle personne attendue; la compter comme vrai positif gonflerait artificiellement la performance.

### 7. Comment distinguez-vous portrait principal et portrait secondaire ?
Le sélecteur combine la position, la taille relative et une marge d'ambiguïté. Il retourne un résultat indéterminé quand les candidats sont trop proches. L'heuristique a reconnu neuf portraits principaux sur les douze annotations courantes; trois cas restent indéterminés.

### 8. Pourquoi ne pas choisir simplement le plus grand visage ?
La règle du plus grand visage peut échouer sur des documents inclinés, des rectos-versos, des arrière-plans ou des faux positifs. Le sélecteur exploite aussi la position et la confiance relative et peut refuser de choisir. Il reste toutefois spécifique à la mise en page étudiée.

### 9. Pourquoi aligner les visages ?
L'alignement réduit les variations de rotation et de position en ramenant les points faciaux sur une géométrie commune. Cela prépare une entrée cohérente pour le modèle, mais ne compense pas un visage occulté, de mauvaise qualité ou très différent.

### 10. Pourquoi SFace ?
SFace a été retenu comme choix d'intégration CPU via ONNX Runtime. Dans notre environnement, les poids téléchargés représentent 36,9 MiB et l'embedding est de 128 dimensions. Ce choix n'est pas une conclusion de précision : aucun test comparatif sur des paires identifiées n'a été possible.

### 11. Quelle distance utilisez-vous ?
Le moteur calcule une similarité cosinus entre embeddings, ainsi que des distances exposées pour l'analyse. La similarité cosinus compare l'orientation des vecteurs. Son sens et sa plage dépendent de l'implémentation et des prétraitements; elle n'est pas une probabilité.

### 12. Pourquoi ne pas fixer un seuil dans le code ?
Un seuil arbitraire pourrait être présenté comme une décision scientifique sans données à l'appui. Le seuil doit être calibré sur des paires positives et négatives adaptées, puis évalué sur un ensemble indépendant. En attendant, le moteur retourne `INDETERMINATE`.

### 13. Quelles données manquent exactement ?
Des paires carte-selfie avec une vérité terrain fiable : plusieurs images de la même personne pour les paires positives et des personnes différentes pour les paires négatives, réunies avec consentement et conditions documentées. Il faut aussi séparer les sujets entre calibration et test.

### 14. Pourquoi les images synthétiques ne suffisent-elles pas ?
Elles peuvent tester la localisation du visage sur des documents, mais elles ne fournissent pas nécessairement des identités cohérentes ni des selfies correspondants. Elles ne permettent donc pas d'estimer les erreurs de vérification d'identité.

### 15. Que signifie FAR et FRR ?
FAR est la proportion de paires différentes acceptées à tort; FRR est la proportion de paires identiques rejetées à tort. Leur compromis dépend du seuil. En contexte sensible, il faut fixer les critères avant l'évaluation et publier les deux taux avec leurs incertitudes.

### 16. Comment évitez-vous les fuites entre entraînement et test ?
Le script de calibration répartit les sujets, pas seulement les lignes de paires. Ainsi, des images d'une même identité ne se retrouvent pas de part et d'autre des partitions. Les paires négatives traversant les partitions sont écartées.

### 17. L'application vérifie-t-elle la validité d'une carte nationale ?
Non. Elle extrait un portrait d'une image et compare des embeddings. Elle ne vérifie ni les éléments de sécurité, ni l'état administratif du document, ni sa provenance.

### 18. Le système empêche-t-il une photo imprimée ou un masque ?
Non. Il n'implémente pas de détection de vivacité ou d'attaque de présentation. Un selfie vidéo, des défis actifs et une évaluation dédiée seraient des travaux séparés, avec leurs propres risques et exigences.

### 19. Que deviennent les images et les embeddings ?
Le prototype les traite localement en mémoire. Les embeddings ne sont pas persistés par le moteur et le PDF n'inclut pas les images. Les journaux n'enregistrent pas les images. Une revue de sécurité complète serait néanmoins nécessaire avant tout déploiement.

### 20. Que mesurent les 22,18 ms ?
C'est la médiane de dix appels SFace à chaud sur CPU après chargement du modèle, sur un visage documentaire synthétique. Ce n'est pas le temps complet de vérification et ce n'est pas une mesure d'exactitude.

### 21. Pourquoi le premier appel est-il plus long ?
Le premier appel inclut l'initialisation du runtime et du modèle alors que les poids étaient déjà présents localement. Il est donc distinct des appels chauds et dépend de la machine et du cache.

### 22. Quels tests ont été réalisés ?
La suite comprend 52 tests automatisés couvrant les modules, les erreurs, les routes API, le moteur et la génération PDF. Un appel SFace réel et un parcours API synthétique ont aussi été exécutés. Ces tests valident le logiciel, pas la décision d'identité.

### 23. Quelle est la principale limite scientifique ?
L'absence d'un dataset de paires carte-selfie représentatif et consentie empêche de calibrer et d'évaluer un seuil. Les résultats de détection ne se substituent pas à cette validation.

### 24. Quelle serait la prochaine étape ?
Définir un protocole de collecte proportionné et consenti, recueillir des paires positives et négatives diversifiées, puis effectuer une calibration sujet-disjointe et une évaluation finale indépendante. Il faudrait également documenter le biais, les erreurs et les conditions d'utilisation.

## Formulation de conclusion orale

« Nous avons réalisé et testé un prototype local qui relie la détection sur document à une comparaison d'embeddings. Sur les 12 documents étudiés, YuNet réduit les faux positifs et présente le meilleur F1, tandis que Haar conserve un rappel légèrement supérieur. Nous ne présentons aucun résultat de vérification d'identité, car le dataset de paires nécessaire à la calibration n'est pas disponible. Le moteur renvoie donc un résultat indéterminé. La prochaine étape est une collecte consentie suivie d'une évaluation indépendante. »
