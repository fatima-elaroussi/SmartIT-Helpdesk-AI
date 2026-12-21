"""Adaptateurs Gemini compatibles avec les signatures historiques de Streamlit."""

from .assistance_hybride import rechercher_fiches_candidates
from .configuration import ConfigurationGemini
from .gemini_v2 import StatutGemini, classifier_zero_shot, generer_assistance_rag


CATEGORIES_OFFICIELLES = [
    "Matériel", "Réseau et VPN", "Accès et mots de passe",
    "Logiciels et applications", "Messagerie", "Impression",
]
PRIORITES_OFFICIELLES = ["Basse", "Moyenne", "Haute"]


def classer_avec_gemini(texte: str) -> dict:
    """Restitue une catégorie V2 au format historique et préserve la priorité locale."""
    avis = classifier_zero_shot(texte, ConfigurationGemini.depuis_environnement())
    if avis.statut != StatutGemini.PROPOSITION:
        # Streamlit conserve alors ses valeurs ML et affiche ce statut public.
        raise RuntimeError(f"Aucune catégorie Gemini retenue ({avis.statut.value}).")
    return {"categorie": avis.categorie, "justification": avis.justification}


def generer_assistance(texte: str, categorie: str, priorite: str, df_similaires) -> dict:
    """Formate le résultat RAG V2 pour les champs attendus par Streamlit."""
    # L'ancien appelant fournit une catégorie et une priorité retenues et ses fiches
    # d'affichage. La recherche V2 est globale ici, faute de confiance ML transmise.
    recherche = rechercher_fiches_candidates(texte)
    aide = generer_assistance_rag(texte, recherche, ConfigurationGemini.depuis_environnement())
    etapes = [f"[{s.kb_id}] {s.solution}" for s in aide.solutions_proposees]
    etapes.extend(f"[{p.kb_id}] Précaution : {p.texte}" for p in aide.precautions)
    return {
        "resume": aide.message,
        "cause_probable": aide.diagnostic_probable or "Cause à déterminer par le technicien.",
        "etapes": etapes or list(aide.informations_manquantes),
        "reponse_utilisateur": "Bonjour, votre ticket a été enregistré. Un technicien vérifiera les suites à donner.",
        "escalade": aide.statut != StatutGemini.PROPOSITION,
    }
