# Dataset de vérification 1:1

## Données attendues

Les expériences visées sont des paires positives (carte et selfie de la même personne) et négatives (carte et selfie de personnes différentes), collectées avec consentement documenté et validées par l'équipe pédagogique. Le dataset IDSpace présent dans `data/raw/` n'est pas ce dataset.

Ne placez pas de vrais documents d'identité, selfies, noms, numéros de document, embeddings ou références de consentement dans Git. Utilisez des identifiants pseudonymes locaux; conservez la table de correspondance séparément et de façon sécurisée. Les fichiers CSV présents dans ce dossier sont ignorés par Git, à l'exception du modèle vide.

## Protocole proposé

1. Recueillir plusieurs conditions de capture par participant, avec consentement explicite et procédure approuvée par l'établissement.
2. Construire des paires positives carte-selfie et des paires négatives carte-autre selfie, sans réutiliser un participant entre ensembles.
3. Extraire les embeddings SFace localement et enregistrer uniquement les distances nécessaires à l'analyse, dans un emplacement privé.
4. Séparer calibration et test par identité, jamais par paire aléatoire. Les paires négatives qui traversent les partitions sont exclues par le script.
5. Publier uniquement des métriques agrégées et documenter la taille du dataset, les conditions de capture et les limites.

## Limite du dataset public

LFW est un benchmark de paires faciales connu, mais il ne contient pas le scénario document d'identité + selfie. La page universitaire d'origine n'est pas accessible dans cette vérification et les conditions de redistribution des images n'ont pas été établies. Il n'est donc pas téléchargé ni utilisé ici. Même si une autorisation d'usage académique était confirmée, LFW ne validerait pas à lui seul les captures d'une carte/selfie marocaines.
