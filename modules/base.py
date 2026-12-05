import sqlite3
import json
import pandas as pd

CHEMIN_DB = "tickets.db"

def obtenir_connexion():
    return sqlite3.connect(CHEMIN_DB, check_same_thread=False)

def initialiser_base():
    """Crée la table tickets si elle n'existe pas encore."""
    con = obtenir_connexion()
    con.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            texte TEXT,
            categorie TEXT,
            priorite TEXT,
            confiance REAL,
            statut TEXT DEFAULT 'Nouveau',
            assistance_json TEXT,
            reponse_finale TEXT
        )
    """)
    con.commit()
    con.close()

def ajouter_ticket(texte: str, categorie: str, priorite: str, confiance: float, assistance: dict) -> int:
    """Enregistre un nouveau ticket et son analyse IA dans SQLite."""
    initialiser_base()
    con = obtenir_connexion()
    curseur = con.cursor()
    curseur.execute(
        """
        INSERT INTO tickets (date, texte, categorie, priorite, confiance, statut, assistance_json, reponse_finale)
        VALUES (datetime('now', 'localtime'), ?, ?, ?, ?, 'Nouveau', ?, ?)
        """,
        (
            texte,
            categorie,
            priorite,
            confiance,
            json.dumps(assistance, ensure_ascii=False),
            assistance.get("reponse_utilisateur", ""),
        ),
    )
    ticket_id = curseur.lastrowid
    con.commit()
    con.close()
    return ticket_id

def charger_tous_tickets() -> pd.DataFrame:
    """Retourne tous les tickets triés par priorité (Haute > Moyenne > Basse) puis par date récente."""
    initialiser_base()
    con = obtenir_connexion()
    requete = """
        SELECT * FROM tickets
        ORDER BY
            CASE priorite
                WHEN 'Haute' THEN 1
                WHEN 'Moyenne' THEN 2
                WHEN 'Basse' THEN 3
                ELSE 4
            END,
            id DESC
    """
    df = pd.read_sql_query(requete, con)
    con.close()
    return df

def resoudre_ticket(ticket_id: int, categorie_validee: str, priorite_validee: str, reponse_validee: str):
    """Permet au technicien de valider la classification, modifier la réponse et marquer le ticket comme Résolu."""
    con = obtenir_connexion()
    con.execute(
        """
        UPDATE tickets
        SET categorie = ?, priorite = ?, reponse_finale = ?, statut = 'Résolu'
        WHERE id = ?
        """,
        (categorie_validee, priorite_validee, reponse_validee, ticket_id),
    )
    con.commit()
    con.close()

# Initialiser la base dès l'importation du module
initialiser_base()