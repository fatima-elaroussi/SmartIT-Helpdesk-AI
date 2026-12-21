"""Priorité proposée à partir des axes métier renseignés."""

PRIORITES = ("Basse", "Moyenne", "Haute")
A_VERIFIER = "À vérifier"

MATRICE_PRIORITE = {
    "faible": {"faible": "Basse", "moyenne": "Basse", "haute": "Moyenne"},
    "modéré": {"faible": "Basse", "moyenne": "Moyenne", "haute": "Haute"},
    "fort": {"faible": "Moyenne", "moyenne": "Haute", "haute": "Haute"},
}


def calculer_priorite(impact: str | None, urgence: str | None) -> str:
    """Applique la matrice du guide SmartIT à deux axes explicites."""
    if not isinstance(impact, str) or not isinstance(urgence, str):
        return A_VERIFIER
    ligne = MATRICE_PRIORITE.get(impact.strip().casefold(), {})
    return ligne.get(urgence.strip().casefold(), A_VERIFIER)
