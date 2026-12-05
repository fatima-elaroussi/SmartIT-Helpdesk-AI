import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Initialisation du client Gemini avec la clé du fichier .env
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODELE_GEMINI = "gemini-3.5-flash-lite"

CATEGORIES_OFFICIELLES = [
    "Matériel",
    "Réseau et VPN",
    "Accès et mots de passe",
    "Logiciels et applications",
    "Messagerie",
    "Impression",
]

PRIORITES_OFFICIELLES = ["Basse", "Moyenne", "Haute"]

def classer_avec_gemini(texte: str) -> dict:
    """Module 4 : Classification zéro exemple (renfort quand confiance ML < 60% ou comparaison)."""
    consigne = f"""
    Tu es un assistant de tri informatique (Helpdesk IT).
    Classe le ticket suivant dans UNE SEULE catégorie parmi : {CATEGORIES_OFFICIELLES}
    Et attribue-lui UNE SEULE priorité parmi : {PRIORITES_OFFICIELLES}
    (Basse = gêne légère, Moyenne = une personne bloquée, Haute = plusieurs personnes ou service critique bloqué).

    Ticket : "{texte}"

    Réponds UNIQUEMENT au format JSON exact :
    {{"categorie": "...", "priorite": "...", "justification": "..."}}
    """
    reponse = client.models.generate_content(
        model=MODELE_GEMINI,
        contents=consigne,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(reponse.text)

def generer_assistance(texte: str, categorie: str, priorite: str, df_similaires) -> dict:
    """Module 6 : Génère le résumé, la cause probable, les étapes et la réponse utilisateur."""
    # Formater les 3 tickets similaires de la base de solutions
    contexte_solutions = ""
    for i, row in df_similaires.iterrows():
        contexte_solutions += f"- Problème connu : {row['probleme']}\n  Solution vérifiée : {row['solution']}\n"

    consigne = f"""
    Tu es un technicien support informatique expert. Analyse ce ticket et aide à sa résolution.
    Catégorie détectée : {categorie}
    Priorité détectée : {priorite}
    Ticket de l'utilisateur : "{texte}"

    Voici les 3 fiches les plus proches issues de notre base de solutions vérifiées :
    {contexte_solutions}

    RÈGLE IMPORTANTE : Appuie-toi d'abord sur les solutions vérifiées ci-dessus.
    Si aucune fiche ne correspond vraiment au problème, ne l'invente pas : indique-le clairement et mets "escalade": true pour transmettre à un technicien spécialisé.

    Réponds UNIQUEMENT avec un objet JSON valide respectant exactement cette structure :
    {{
        "resume": "Résumé clair en 1 phrase du problème",
        "cause_probable": "Cause technique la plus probable",
        "etapes": ["Étape 1...", "Étape 2...", "Étape 3..."],
        "reponse_utilisateur": "Message poli et rassurant prêt à envoyer à l'utilisateur (en précisant qu'il s'agit d'une première assistance IA validée par le support)",
        "escalade": false
    }}
    """
    reponse = client.models.generate_content(
        model=MODELE_GEMINI,
        contents=consigne,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return json.loads(reponse.text)