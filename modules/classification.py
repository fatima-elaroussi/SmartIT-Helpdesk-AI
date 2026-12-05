import re
import joblib

# Charger une seule fois les deux modèles entraînés
modele_cat = joblib.load("modeles/modele_categorie.joblib")
modele_prio = joblib.load("modeles/modele_priorite.joblib")

def nettoyer_texte(texte: str) -> str:
    texte = str(texte).lower()
    formules = [
        r"^bonjour\s*(l'équipe it)?\s*[,:!]?\s*",
        r"^urgent\s*(svp)?\s*[,:!]?\s*",
        r"^aide\s*svp\s*[,:!]?\s*",
        r"merci d'avance pour votre aide\.?",
        r"cordialement\.?",
        r"merci\.?",
    ]
    for motif in formules:
        texte = re.sub(motif, " ", texte)
    return re.sub(r"\s+", " ", texte).strip()

def classer_ticket(texte: str) -> dict:
    """Prédit la catégorie, la priorité et leurs niveaux de confiance."""
    texte_propre = nettoyer_texte(texte)

    # Prédiction de la catégorie
    probas_cat = modele_cat.predict_proba([texte_propre])[0]
    idx_cat = probas_cat.argmax()
    categorie = str(modele_cat.classes_[idx_cat])
    confiance_cat = float(probas_cat[idx_cat])

    # Prédiction de la priorité
    probas_prio = modele_prio.predict_proba([texte_propre])[0]
    idx_prio = probas_prio.argmax()
    priorite = str(modele_prio.classes_[idx_prio])
    confiance_prio = float(probas_prio[idx_prio])

    return {
        "categorie": categorie,
        "confiance_categorie": confiance_cat,
        "priorite": priorite,
        "confiance_priorite": confiance_prio,
        "a_verifier": confiance_cat < 0.60  # Règle du guide : seuil 60 %
    }