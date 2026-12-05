import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Charger la base de solutions vérifiées
base_solutions = pd.read_csv("data/base_solutions.csv")

# Préparer le vectoriseur TF-IDF sur tous les problèmes connus
vectoriseur = TfidfVectorizer(ngram_range=(1, 2))
matrice_problemes = vectoriseur.fit_transform(base_solutions["probleme"])

def trouver_similaires(texte: str, k: int = 3) -> pd.DataFrame:
    """Retourne les k fiches de solutions les plus proches du ticket."""
    vecteur_ticket = vectoriseur.transform([texte])
    scores = cosine_similarity(vecteur_ticket, matrice_problemes)[0]
    meilleurs_indices = scores.argsort()[::-1][:k]
    return base_solutions.iloc[meilleurs_indices].assign(score=scores[meilleurs_indices])