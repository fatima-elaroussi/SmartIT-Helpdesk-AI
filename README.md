# SmartIT Helpdesk AI V2.0 · Secours local Windows

La version de soutenance utilise `app_v2.py`, le SVM calibré `v2-exp-001`, la matrice de priorité et les 56 fiches locales. Le lancement crée une base vide `tickets_demo.db` au premier démarrage. Les essais suivants réutilisent cette base. Les fichiers de travail restent séparés.

## Démarrage

1. Extraire le ZIP dans un dossier accessible en écriture. Sur le poste de développement, ouvrir directement la racine du projet.
2. Double-cliquer sur `VERIFIER_SMARTIT.bat`. Contrôler Python, Streamlit, le port et la réponse VPN 809.
3. Double-cliquer sur `LANCER_SMARTIT.bat`. Si le navigateur reste fermé, ouvrir `http://127.0.0.1:8501`. Conserver la console ouverte. Arrêter avec Ctrl+C.

En cas de conflit de port, utiliser `.\LANCER_SMARTIT.bat --port 8502` depuis PowerShell. Les lanceurs utilisent `.venv312\Scripts\python.exe` si présent, sinon le Python disponible sur le PATH. Ils neutralisent les quatre services et les clés dans leur propre processus. L’application V2 lit l’environnement du processus. Le fichier `.env` est inutile pour la démonstration.

## Installation sur un autre poste

Prévoir Windows et Python **3.12.7**. Le poste de référence utilise Streamlit 1.68.0, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 et tzdata 2026.6. Les imports de l’application comprennent aussi Pillow, PyAV, httpx, Pydantic et les SDK google-genai et groq, même lorsque les services sont désactivés. Les dépendances transitives sont listées dans `requirements.txt`, encodé en UTF-16 avec BOM. Les 111 versions indiquées correspondent à l’environnement testé. Le fichier comprend également les outils de développement et d’analyse.

Dans PowerShell, depuis la racine extraite, pour un nouvel environnement disposant d’un accès au dépôt de paquets autorisé

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m pip check
.\VERIFIER_SMARTIT.bat
.\LANCER_SMARTIT.bat
```

Pour une installation sans Internet, préparer à l’avance un répertoire de roues compatibles Windows et Python 3.12, incluant les dépendances transitives. Utiliser `.\.venv312\Scripts\python.exe -m pip install --no-index --find-links D:\roues -r requirements.txt`. Le ZIP contient les sources et les ressources locales. Python, l’environnement virtuel et les roues doivent être fournis séparément. L'installation sur une autre machine reste à vérifier.

## Restauration et vérification

Comparer le SHA-256 du ZIP avec le fichier compagnon `.sha256` à l’aide de `Get-FileHash -Algorithm SHA256 .\SmartIT_Secours_Final.zip`. Extraire vers un dossier neuf, puis contrôler les empreintes depuis sa racine, avant toute installation.

```powershell
$manifest = Get-Content -Raw -Encoding UTF8 .\MANIFESTE_SHA256.json | ConvertFrom-Json
$manifest.PSObject.Properties | ForEach-Object {
    if ((Get-FileHash -LiteralPath $_.Name -Algorithm SHA256).Hash -ne $_.Value) { throw $_.Name }
}
```

En cas de corruption, conserver le dossier actuel et extraire une nouvelle copie. La base de démonstration est indépendante des bases de travail. Pour conserver son historique lors d’une restauration, arrêter le serveur et copier uniquement votre propre `tickets_demo.db` vers un emplacement encore libre. Vérifier ensuite avec le lanceur.

**Ressources de démarrage** · `app_v2.py`, `modules/`, `assets/smartit_v2.css`, `migrations/002_sqlite.sql`, `scripts/secours_smartit.py`, `scripts/migrer_sqlite_v2.py`, `modeles/experimental_v2/v2-exp-001/`, `modeles/modele_priorite.joblib` et `data/knowledge/base_solutions_v2.csv`. Le modèle historique de priorité sert de repère. La décision métier vient de la matrice.

**Périmètre scientifique** · Les notebooks sont conservés pour consultation. La sauvegarde de soutenance contient les synthèses agrégées et les graphiques. Les corpus d’entraînement, le test humain, les bases privées, les journaux, les clés, les caches et les environnements restent dans leurs emplacements d’origine. Les analyses nécessitant ces ressources se reproduisent depuis le workspace complet autorisé. Aucune campagne réelle ne fait partie du lancement. Les tests de développement complets se lancent dans le workspace avec `.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests`.

[Scénario](docs/DEMONSTRATION_SOUTENANCE.md) · [Bilan](docs/BILAN_FINAL_SMARTIT.md) · [Questions du jury](docs/QUESTIONS_JURY_SMARTIT.md)
