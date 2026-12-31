# Moteur de classification SmartIT Helpdesk AI

Le moteur V2 s’utilise depuis Python. L’application Streamlit continue d’appeler la fonction historique `classer_ticket(texte)` et de lire les cinq champs existants. Les cheminements V2 et les décisions du technicien sont disponibles pour une intégration ultérieure.

## Entraîner et vérifier

Depuis la racine du dépôt, avec PowerShell.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.entrainer_modele_experimental
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

Le script produit `modeles/experimental_v2/v2-exp-001/modele_categorie.joblib` et le fichier `modele_categorie.json` associé. Il utilise les 375 tickets candidats et leur corps français. La recette reprend le notebook 8 avec TF-IDF `char_wb` de 3 à 5, `LinearSVC(C=0.5)` avec pondération standard, puis une sigmoïde sur trois sous-plis par `group_id`. Avec `ensemble=False`, la calibration utilise les marges hors pli et le SVM d’inférence est ajusté sur l’ensemble de développement. [Documentation de CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)

Les métadonnées donnent les classes dans leur ordre de prédiction, les hyperparamètres, les versions, les empreintes SHA-256 et le bilan des sous-plis. Une relance sur la même version vérifie la paire déjà publiée. Avec une recette ou des données modifiées, créer une nouvelle version avec `--version`. Le chargeur expérimental contrôle l’empreinte et la version de Scikit-learn. Le format Joblib est destiné ici aux fichiers locaux de confiance. [Persistance des modèles Scikit-learn](https://scikit-learn.org/stable/model_persistence.html)

Les tests réels chargent les fichiers locaux et comparent le contrat Streamlit à une prédiction directe des anciens modèles. Ils contrôlent la calibration par groupes, les six classes, l’ordre et la somme des probabilités, ainsi que le classement des trois catégories. Les seuils aux limites, les avis Gemini et ses pannes sont testés avec des mocks. La matrice de priorité est vérifiée sur ses neuf combinaisons et sur les axes inconnus.

## Points d’entrée

| Module | Point d’entrée |
|---|---|
| `configuration.py` | `ConfigurationClassification` sélectionne le mode et le fichier actif, règle le seuil et active éventuellement Gemini. Le mode historique et Gemini désactivé sont les valeurs initiales. |
| `classification.py` | `classer_ticket` répond au contrat historique. `charger_modele_categorie` expose `predire`, `probabilites` et `top_categories`. |
| `routage.py` | `MoteurClassification.analyser` construit un résultat structuré. `valider_par_technicien` renseigne séparément la catégorie et la priorité finales sur saisie explicite. |
| `priorite.py` | `calculer_priorite` applique la matrice du [guide de validation](guide_validation_smartit_v2.md) et renvoie « À vérifier » si un axe est inconnu. |

Le modèle expérimental reçoit le corps tel qu’il a été utilisé à l’entraînement. Le modèle historique de catégorie et celui de priorité utilisent le nettoyage d’origine. Un texte de moins de trois caractères alphanumériques ou dépourvu de lettre est signalé comme insuffisant.

## Routage et résultat

Le seuil opérationnel expérimental est **0,60**. La constante `SEUIL_COMPARAISON` permet d’essayer **0,70** avec le même moteur.

| Situation | Décision |
|---|---|
| Confiance au moins égale au seuil | ML accepté. |
| Confiance inférieure, Gemini activé et déclaré disponible | Gemini recommandé. |
| Confiance inférieure avec Gemini inactif ou indisponible | Validation humaine nécessaire, avec la suggestion ML et son score. |
| Texte insuffisant ou modèle de catégorie indisponible | Validation humaine nécessaire. |

Le résultat contient la catégorie ML, sa confiance, les deux alternatives suivantes, la version et le seuil utilisés. L’avis Gemini occupe son propre champ. L’appelant peut fournir explicitement un adaptateur `service_gemini` pour obtenir un deuxième avis dans la branche recommandée. En l’absence d’adaptateur, `gemini_disponible=True` produit uniquement la recommandation. Une réponse reçue, concordante ou divergente, conduit à une revue humaine et conserve la proposition ML. Une panne ou une classe inconnue suit le même parcours de revue.

Les champs `priorite_ml`, `priorite_metier` et `priorite_finale` représentent respectivement le repère historique, le calcul à partir des axes saisis et la décision du technicien. Le statut reste « À valider » après une décision ML ou Gemini.

```python
from modules.configuration import ConfigurationClassification, ModeClassification
from modules.routage import MoteurClassification

moteur = MoteurClassification(
    ConfigurationClassification(mode=ModeClassification.EXPERIMENTAL)
)
resultat = moteur.analyser(
    "Je ne peux plus imprimer depuis ce matin.",
    impact="Modéré",
    urgence="Moyenne",
)
print(resultat.en_dict())
```

## Démonstrations locales

Ces tickets fictifs illustrent la mécanique de décision. Les scores sont des sorties d’inférence et ne constituent pas une évaluation scientifique.

| Description | Seuil | Suggestion et confiance | Décision | Priorité ML / métier |
|---|---:|---|---|---|
| Documents bloqués dans la file d’impression HP LaserJet | 0,60 | Impression · 85,4 % | ML accepté | Moyenne / Moyenne |
| « Je ne peux plus imprimer depuis ce matin. » | 0,60 | Impression · 66,6 % | ML accepté | Haute / Moyenne |
| Même description | 0,70 | Impression · 66,6 % | Validation humaine nécessaire | Haute / Moyenne |
| « Le PC se fige quand j’ouvre le portail de paie. » | 0,60 | Logiciels et applications · 37,8 % | Validation humaine nécessaire, Gemini désactivé | Basse / À vérifier |

Sur le ticket du portail de paie, un mock répondant « Matériel » remplit `categorie_gemini`. La suggestion ML « Logiciels et applications » reste présente avec sa confiance et le désaccord est présenté au technicien. Aucun appel Gemini réel n’intervient dans ces démonstrations. Les catégories restent des annotations candidates et le modèle reste expérimental.
