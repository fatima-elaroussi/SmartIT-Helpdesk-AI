# SmartIT Helpdesk AI — Notre projet à quatre

## Le point de départ — Le problème

« Je travaille de chez moi et mon VPN ne se connecte plus. » Quand le support reçoit ce message, il doit comprendre la panne, décider si elle est urgente et trouver une solution. Nous avons créé SmartIT pour aider le technicien à faire ce premier tri plus vite, tout en lui laissant la décision finale.

## Étape 1 — Préparer les données

Nous sommes partis de 240 tickets, c’est-à-dire des messages qui décrivent des incidents. Après avoir retiré 11 doublons et ajouté 146 exemples traduits, nous avons obtenu 375 descriptions à étudier. Nous les avons regroupées en six catégories. Notre exemple appartient à « Réseau et VPN ».

## Étape 2 — Apprendre à l’ordinateur à trier les tickets

Nous avons montré à l’ordinateur des messages avec leur catégorie pour qu’il apprenne à reconnaître les indices utiles. C’est le principe du Machine Learning. Après plusieurs essais, nous avons retenu un modèle appelé SVM. Il repère de petits groupes de lettres, ce qui l’aide même quand un mot est mal écrit. Il fonctionne hors ligne et donne un niveau de confiance.

## Étape 3 — Trouver des solutions déjà connues

Nous avons ensuite relié SmartIT à 56 fiches de dépannage. Pour notre panne de VPN, l’application compare les mots du message à ceux des fiches. Elle propose jusqu’à trois fiches assez proches. Si aucune n’atteint le seuil de 0,30, elle le signale au lieu de proposer une solution sans rapport.

## Étape 4 — Demander un second avis à Gemini

En mode connecté, avec l’accord de l’utilisateur, SmartIT peut demander un second avis à Gemini quand la confiance du modèle local descend sous 60 %. C’est notre approche hybride. Même si la catégorie est claire, Gemini peut aussi s’appuyer sur les fiches trouvées pour expliquer une cause possible et proposer des vérifications.

## Étape 5 — Accepter la voix et les images

Si le message d’erreur du VPN est difficile à recopier, l’utilisateur peut joindre une capture d’écran ou raconter le problème à voix haute. Avec son accord, Gemini lit la capture et Whisper, via Groq, transforme la voix en texte. L’utilisateur peut corriger la description avant de la confirmer.

## Étape 6 — Enregistrer le ticket et laisser le technicien décider

Nous avons ajouté deux questions pour fixer la priorité. Qui est touché et combien de temps le travail peut-il attendre ? SmartIT combine ces réponses, appelées impact et urgence, puis enregistre le ticket et les propositions dans une base locale appelée SQLite. Le technicien peut corriger le classement, adapter la réponse et valider la résolution.

## Étape 7 — Réunir le tout dans une application web

Avec Streamlit, nous avons créé trois espaces. L’utilisateur déclare la panne et retrouve son numéro de ticket et les conseils proposés. Le technicien consulte sa file de travail, le diagnostic et l’historique. Le tableau de bord montre ensuite combien de tickets restent à traiter et quelles pannes reviennent le plus souvent.

## Étape 8 — Vérifier si le tri fonctionne

Sur 60 tickets rédigés par des personnes, 58 étaient comparables après un filtrage de confidentialité et une réponse inutilisable. Le modèle local a trouvé la bonne catégorie **51 fois sur 58**, Gemini **57 fois** et l’approche hybride simulée **55 fois**. Pour la catégorie seule, cette dernière aurait demandé **17 appels à Gemini au lieu de 58**. Ces premiers résultats concernent le texte uniquement.

## Les fichiers clés à connaître

- `app_v2.py` — Les écrans de l’application.
- `modules/classification.py` — La prédiction de la catégorie.
- `modules/priorite.py` — Le calcul de la priorité.
- `modules/similarite.py` — La recherche de fiches.
- `modules/base_v2.py` — L’enregistrement et le suivi des tickets.
- [BILAN_FINAL_SMARTIT.md](BILAN_FINAL_SMARTIT.md) — Les résultats détaillés.

## Répartition simple à quatre

- **Personne 1 · Introduction et étape 1** — Présenter la panne de VPN et expliquer comment nous avons préparé les exemples.
- **Personne 2 · Étapes 2 et 3** — Expliquer comment SmartIT classe la panne puis retrouve des fiches.
- **Personne 3 · Étapes 4 à 6** — Montrer le rôle de Gemini, de la voix, des images et du technicien.
- **Personne 4 · Étapes 7 et 8** — Faire la démonstration, montrer le tableau de bord et conclure avec les résultats.

## Deuxième partie — Comment nous avons construit SmartIT à quatre

### 1. Préparer notre espace de travail

Nous avons créé `.venv/` pour installer les outils Python du projet et complété `requirements.txt` pour que chacun puisse installer les mêmes outils. Nous avons placé les clés des services externes dans le fichier local `.env` et utilisé `.gitignore` pour les garder hors de Git.

### 2. Rassembler les exemples et les solutions

Dans `data/`, nous avons préparé `data/tickets_entrainement.csv` pour apprendre à trier les incidents, `data/tickets_test_humain.csv` pour vérifier les prédictions et `data/base_solutions.csv` pour retrouver des conseils de dépannage.

### 3. Entraîner nos premiers modèles

Dans `notebooks/1_exploration_donnees.ipynb`, nous avons vérifié la répartition des tickets. Dans `notebooks/2_entrainement_evaluation.ipynb`, nous avons comparé plusieurs méthodes, puis enregistré les modèles dans `modeles/modele_categorie.joblib` pour reconnaître le type de panne et `modeles/modele_priorite.joblib` pour estimer la priorité à partir du texte.

### 4. Relier les premiers outils à une page web

Nous avons créé `modules/classification.py` pour classer le ticket, `modules/similarite.py` pour trouver des fiches proches et `modules/ia_generative.py` pour demander de l’aide à Gemini. Avec `modules/base.py`, nous avons enregistré les tickets dans la base SQLite locale `tickets.db`. Nous avons réuni ces fonctions dans une première interface Streamlit, `app.py`.

### 5. Enrichir les données et améliorer le classement

Nous avons regroupé les exemples dans `notebooks/6_construction_dataset_v2.ipynb`, comparé les modèles dans `notebooks/7_entrainement_comparaison_ml.ipynb` et ajusté leurs scores de confiance dans `notebooks/8_optimisation_calibration_ml.ipynb`. Nous avons enregistré le SVM retenu dans `modeles/experimental_v2/v2-exp-001/modele_categorie.joblib`. Pour la priorité, nous avons créé `modules/priorite.py` afin de tenir compte de l’impact et de l’urgence.

### 6. Organiser le renfort de Gemini

Nous avons défini dans `modules/routage.py` quand demander un second avis et regroupé les échanges avec Gemini dans `modules/gemini_v2.py`. Nous avons enrichi les fiches dans `data/knowledge/base_solutions_v2.csv`. Le fichier `modules/assistance_hybride.py` relie la recherche de fiches aux conseils proposés, et `modules/securite.py` aide à repérer les informations sensibles.

### 7. Accepter la voix et les captures d’écran

Nous avons ajouté `modules/audio.py` pour transformer un enregistrement en texte avec Whisper et `modules/vision.py` pour lire une capture avec Gemini. Nous avons ainsi permis à l’utilisateur de vérifier le texte obtenu avant l’analyse.

### 8. Réunir les fonctions dans l’application de soutenance

Nous avons construit les écrans dans **`app_v2.py`**, le fichier utilisé pour la démonstration. Nous avons relié les étapes de déclaration dans `modules/application_v2.py`, organisé le suivi des tickets et des décisions dans `modules/base_v2.py` et préparé les statistiques dans `modules/tableau_de_bord_v2.py`. Nous avons ensuite ajouté `modules/compte_rendu.py` pour conserver les conseils proposés.

### 9. Vérifier le parcours et mesurer les résultats

Nous avons complété `tests/test_application_v2.py` pour vérifier le fonctionnement de l’application. Dans `notebooks/11_evaluation_finale_ml_gemini_hybride.ipynb`, nous avons comparé le modèle local, Gemini et l’approche hybride simulée sur les mêmes 58 tickets. Nous avons résumé les résultats et leurs limites dans `docs/BILAN_FINAL_SMARTIT.md`.

### 10. Préparer la soutenance sur `develop-final`

Nous avons documenté dans `README.md` les deux façons de lancer SmartIT. Le fichier `LANCER_CONNECTE.bat` permet d’utiliser les services externes et `LANCER_SMARTIT.bat` lance le mode hors ligne. Enfin, nous avons préparé le scénario dans `docs/DEMONSTRATION_SOUTENANCE.md` et les réponses aux questions possibles dans `docs/QUESTIONS_JURY_SMARTIT.md`.
