# SmartIT Helpdesk AI

SmartIT aide le support à classer les incidents et à préparer une réponse. Le technicien garde la décision finale. Pour une présentation, utiliser des incidents fictifs et ne saisir aucun mot de passe.

## Lancer sous Windows

Ouvrir PowerShell à la racine du projet. Choisir un seul mode. Les deux lanceurs ouvrent `app_v2.py` et utilisent la même base locale `tickets_demo.db`, créée si nécessaire. Une nouvelle session conserve donc les dossiers précédents. Arrêter le serveur avec Ctrl+C avant de le relancer.

### Sans Internet

Avec l’environnement installé sur le poste de soutenance, exécuter les deux commandes suivantes.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.secours_smartit verifier
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.secours_smartit lancer
```

Ouvrir http://127.0.0.1:8501. Si le port est occupé, ajouter `--port 8503` aux deux commandes. Les quatre services externes sont désactivés. Les scripts `VERIFIER_SMARTIT.bat` et `LANCER_SMARTIT.bat` utilisent en priorité `.venv312`, puis le Python du PATH.

### Avec Gemini et Groq

Le lanceur connecté cherche `.venv`, puis `.venv312`. Placer les clés personnelles dans le fichier local `.env`, exclu de Git. Remplacer les valeurs vides uniquement pour les services souhaités. Chaque option peut être désactivée avec `0`.

```dotenv
GEMINI_API_KEY=
GROQ_API_KEY=
SMARTIT_GEMINI_MODELE=gemini-3.5-flash-lite
SMARTIT_GEMINI_CLASSIFICATION_ACTIVE=1
SMARTIT_GEMINI_ASSISTANCE_ACTIVE=1
SMARTIT_GEMINI_VISION_ACTIVE=1
SMARTIT_AUDIO_ACTIVE=1
```

Exécuter `.\LANCER_CONNECTE.bat` et ouvrir http://127.0.0.1:8502. Relancer après modification du fichier. Un badge « configuré » indique la présence des paramètres. La disponibilité du fournisseur dépend aussi du réseau et des quotas. Les transmissions nécessitent un consentement explicite.

## Du ticket à la décision

1. **Déclaration** — Saisir le texte ou relire la transcription Whisper ou l’extraction Gemini Vision. Confirmer la description, l’impact et l’urgence.
2. **Classification** — Le SVM linéaire calibré utilise des fragments de 3 à 5 caractères pondérés par TF-IDF. Sous 60 % de confiance, un second avis peut être demandé à Gemini. La priorité dépend de la matrice impact × urgence.
3. **Assistance** — La recherche locale retient jusqu’à trois fiches à partir de 0,30 de similarité. L’assistance Gemini s’appuie sur les fiches et peut intervenir indépendamment de la confiance ML. La création conserve le compte rendu filtré dans SQLite.
4. **Espace technicien** — Consulter le diagnostic, modifier le brouillon, justifier la décision et confirmer catégorie et priorité pour résoudre le ticket. Le nom saisi sert à la traçabilité. L’application de démonstration ne fournit pas d’authentification.
5. **Tableau de bord** — Suivre les volumes, la confiance moyenne et les répartitions. Le volet avancé présente les tendances, les corrections humaines et les désaccords.

## Résultats pour la soutenance

Le [notebook 11](notebooks/11_evaluation_finale_ml_gemini_hybride.ipynb) contient les graphiques et les résultats enregistrés. Sur 60 tickets humains, un texte a été écarté par le filtre de confidentialité et une réponse sur 59 était inexploitable. Les trois méthodes sont comparées sur les **58 mêmes tickets**.

| Méthode | F1 macro catégorie | F1 macro priorité |
|---|---:|---:|
| ML local | 87,89 % | 49,33 % |
| Gemini sans exemples | 98,25 % | 53,19 % |
| Routage hybride simulé | 94,91 % | 60,37 % |

Le renfort de catégorie seul nécessiterait 17 appels sur 58. Avec la priorité prédite sur texte, il en faudrait 53. Cette simulation réutilise les réponses Gemini réelles et ne mesure ni la matrice métier ni les décisions humaines. Le jeu a déjà été consulté pendant le développement. Il reste à valider les résultats sur de nouveaux incidents indépendants.

**Pour présenter**, ouvrir le notebook enregistré sans réexécuter les cellules. Les journaux de réponses restent locaux. Sans cache, une exécution par défaut produit uniquement les scores ML. Le corpus candidat complet `data/processed/tickets_entrainement_v2_candidats.csv` est exclu de Git. Il est nécessaire à certaines expériences et à cinq tests, mais le modèle déjà entraîné fonctionne sans ce fichier.

## Installation sur un autre poste

Le poste de soutenance utilise Python 3.13 dans `.venv`. La procédure ci-dessous décrit une installation distincte sous Python 3.12. Le poste de référence utilise Streamlit 1.68.0, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 et tzdata 2026.6. Les imports de l’application comprennent aussi Pillow, PyAV, httpx, Pydantic et les SDK google-genai et groq, même lorsque les services sont désactivés. Les dépendances transitives sont listées dans `requirements.txt`, encodé en UTF-16 avec BOM. Le poste de soutenance utilise PyAV 19.0.2. Pour une installation neuve, remplacer la ligne av==19.0.0 du fichier de dépendances dans une copie locale par av==19.0.2 avant installation. Le fichier comprend également les outils de développement et d’analyse.

Dans PowerShell, depuis la racine extraite, pour un nouvel environnement disposant d’un accès au dépôt de paquets autorisé

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m pip check
.\VERIFIER_SMARTIT.bat
.\LANCER_SMARTIT.bat
```

Pour une installation sans Internet, préparer à l’avance un répertoire de roues compatibles Windows et Python 3.12, incluant les dépendances transitives. Utiliser `.\.venv312\Scripts\python.exe -m pip install --no-index --find-links D:\roues -r requirements.txt`. Le ZIP contient les sources et les ressources locales. Python, l’environnement virtuel et les roues doivent être fournis séparément. L'installation sur une autre machine reste à vérifier.

## Restauration depuis une archive fournie avec son manifeste

Comparer le SHA-256 du ZIP avec le fichier compagnon `.sha256` à l’aide de `Get-FileHash -Algorithm SHA256 .\SmartIT_Secours_Final.zip`. Extraire vers un dossier neuf, puis contrôler les empreintes depuis sa racine, avant toute installation.

```powershell
$manifest = Get-Content -Raw -Encoding UTF8 .\MANIFESTE_SHA256.json | ConvertFrom-Json
$manifest.PSObject.Properties | ForEach-Object {
    if ((Get-FileHash -LiteralPath $_.Name -Algorithm SHA256).Hash -ne $_.Value) { throw $_.Name }
}
```

En cas de corruption, conserver le dossier actuel et extraire une nouvelle copie. La base de démonstration est indépendante des bases de travail. Pour conserver son historique lors d’une restauration, arrêter le serveur et copier uniquement votre propre `tickets_demo.db` vers un emplacement encore libre. Vérifier ensuite avec le lanceur.

**Ressources de démarrage** · `app_v2.py`, `modules/`, `assets/smartit_v2.css`, `migrations/002_sqlite.sql`, `scripts/secours_smartit.py`, `scripts/migrer_sqlite_v2.py`, `modeles/experimental_v2/v2-exp-001/`, `modeles/modele_priorite.joblib` et `data/knowledge/base_solutions_v2.csv`. Le modèle de priorité sur texte sert de repère. La décision métier vient de la matrice.

**Tests locaux** — Depuis le projet, exécuter `.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests`. Les tests de fournisseurs utilisent des simulations.

[Scénario](docs/DEMONSTRATION_SOUTENANCE.md) · [Bilan](docs/BILAN_FINAL_SMARTIT.md) · [Questions du jury](docs/QUESTIONS_JURY_SMARTIT.md)
