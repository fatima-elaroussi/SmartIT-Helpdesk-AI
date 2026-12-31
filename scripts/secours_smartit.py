"""Contrôle et lancement local du démonstrateur SmartIT Helpdesk AI sous Windows."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tickets_demo.db"
HOTE = "127.0.0.1"
SCHEMA = ROOT / "migrations/002_sqlite.sql"
VPN = "Le VPN Windows affiche l'erreur 809 lors de la connexion."


def environnement_local():
    for nom in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        os.environ.pop(nom, None)
    for service in ("GEMINI_CLASSIFICATION", "GEMINI_ASSISTANCE", "GEMINI_VISION", "AUDIO"):
        os.environ[f"SMARTIT_{service}_ACTIVE"] = "0"
    os.environ["SMARTIT_V2_DB_PATH"] = str(BASE)
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"


def verifier_port(port):
    with socket.socket() as s:
        try:
            s.bind((HOTE, port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} indisponible. Essayer --port 8502.") from exc


def verifier_base(chemin):
    from scripts.migrer_sqlite_v2 import verifier_integrite
    from modules.base_v2 import ouvrir_sqlite, VERSION_SCHEMA
    with closing(ouvrir_sqlite(chemin, lecture_seule=True)) as db:
        verifier_integrite(db)
        if db.execute("PRAGMA user_version").fetchone()[0] != VERSION_SCHEMA:
            raise ValueError("Schéma de démonstration incompatible.")
        for table in ("tickets", "analyses_ia", "sources_rag", "validations_humaines", "historique_evenements"):
            db.execute(f"SELECT 1 FROM {table} LIMIT 1")


def initialiser_base():
    """Appliquer la migration du projet à une base vide, sans importer de tickets."""
    from scripts.migrer_sqlite_v2 import _appliquer_schema
    from modules.base_v2 import ouvrir_sqlite
    if BASE.exists():
        verifier_base(BASE)
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as dossier:
        chemin = Path(dossier) / "demo.db"
        with closing(sqlite3.connect(chemin)) as db:
            db.execute("""CREATE TABLE tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, texte TEXT,
                categorie TEXT, priorite TEXT, confiance REAL, statut TEXT DEFAULT 'Nouveau',
                assistance_json TEXT, reponse_finale TEXT)""")
        with closing(ouvrir_sqlite(chemin)) as db:
            _appliquer_schema(db)
        verifier_base(chemin)
        # Sous Windows, rename refuse une destination déjà créée entre-temps.
        chemin.rename(BASE)


def verifier(port):
    if sys.version_info < (3, 12):
        raise RuntimeError("Python 3.12 requis. Utiliser .venv312.")
    print(f"Python {sys.version.split()[0]} | {sys.executable}", flush=True)
    verifier_port(port)
    for fichier in ("app_v2.py", "assets/smartit_v2.css", "migrations/002_sqlite.sql",
                    "modeles/experimental_v2/v2-exp-001/modele_categorie.json",
                    "modeles/experimental_v2/v2-exp-001/modele_categorie.joblib",
                    "modeles/modele_priorite.joblib", "data/knowledge/base_solutions_v2.csv"):
        if not (ROOT / fichier).is_file():
            raise FileNotFoundError(f"Ressource manquante : {fichier}")
    import streamlit
    import app_v2
    from modules.application_v2 import analyser_declaration, cle_gemini_disponible
    from modules.classification import charger_modele_categorie
    from modules.configuration import (CATEGORIES, ConfigurationAudio, ConfigurationClassification,
                                       ConfigurationGemini, ModeClassification)
    from modules.similarite import charger_base_connaissances
    ZoneInfo("Africa/Casablanca")
    gemini = ConfigurationGemini.depuis_environnement()
    if (cle_gemini_disponible() or gemini.classification_active or gemini.assistance_active
            or gemini.vision_active or ConfigurationAudio.depuis_environnement().active):
        raise RuntimeError("Services externes encore actifs.")
    if Path(app_v2.__file__).resolve().parent != ROOT:
        raise RuntimeError("Application chargée depuis un autre dossier.")
    fiches = charger_base_connaissances()
    charger_modele_categorie(ConfigurationClassification(mode=ModeClassification.EXPERIMENTAL))
    resultat = analyser_declaration(VPN, modalite="texte", impact="faible", urgence="haute",
                                    configuration=gemini, confirmation_utilisateur=True)
    c = resultat.analyse.classification
    if (c.version_modele != "v2-exp-001" or c.categorie_ml not in CATEGORIES or c.seuil_utilise != 0.60
            or c.priorite_ml is None or c.priorite_metier != "Moyenne" or resultat.reponses_gemini):
        raise RuntimeError("Classification locale ou priorité indisponible.")
    if not resultat.analyse.recherche_rag.fiches:
        raise RuntimeError("Recherche documentaire indisponible.")
    if BASE.is_symlink() or (BASE.exists() and any(p.samefile(BASE) for p in ROOT.glob("tickets*.db") if p != BASE)):
        raise RuntimeError("La base de démonstration doit être distincte.")
    if BASE.exists():
        verifier_base(BASE)
    print(f"Streamlit {streamlit.__version__} | {c.version_modele} | {len(fiches)} fiches")
    print(f"VPN 809 : {c.categorie_ml} ({c.confiance_ml:.2%}) | {c.priorite_metier} | "
          f"{resultat.analyse.recherche_rag.fiches[0].fiche.kb_id}")
    print(f"Mode local | {HOTE}:{port} disponible | SQLite demo "
          f"{'verifiee' if BASE.exists() else 'a creer au lancement'}", flush=True)


def ouvrir_navigateur(port):
    adresse = f"http://{HOTE}:{port}/"
    for _ in range(120):
        try:
            with socket.create_connection((HOTE, port), timeout=1):
                pass
        except OSError:
            time.sleep(0.5)
            continue
        if not webbrowser.open(adresse):
            print("Ouvrir manuellement", adresse, flush=True)
        return
    print("Demarrage lent. Ouvrir manuellement", adresse, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["verifier", "lancer"])
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choisir un port entre 1024 et 65535.")
    environnement_local()
    verifier(args.port)
    if args.action == "verifier":
        return 0
    initialiser_base()
    print(f"SmartIT Helpdesk AI | http://{HOTE}:{args.port}/ | Ctrl+C pour arreter.", flush=True)
    if os.getenv("SMARTIT_SANS_NAVIGATEUR") != "1":
        threading.Thread(target=ouvrir_navigateur, args=(args.port,), daemon=True).start()
    return subprocess.call([sys.executable, "-B", "-m", "streamlit", "run", str(ROOT / "app_v2.py"),
                            "--server.address", HOTE, "--server.port", str(args.port),
                            "--server.headless", "true", "--browser.gatherUsageStats", "false",
                            "--theme.base", "light", "--theme.primaryColor", "#205EBE",
                            "--server.fileWatcherType", "none"], cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Controle SmartIT impossible : {exc}", file=sys.stderr)
        sys.exit(1)
