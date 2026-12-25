"""Vérification locale préalable des offres gratuites du Notebook 9."""

import hashlib
import json
from pathlib import Path


def verifier_confirmation_gratuite(dossier, configuration, modeles):
    """Refuser toute annotation réelle en l'absence de confirmation des comptes."""
    chemin = Path(dossier) / "complet_preparer/confirmation_offres_gratuites.json"
    if not chemin.is_file():
        raise ValueError("Budget 0 DH : offres gratuites non confirmées. Vérifier les consoles avant tout lancement réel.")
    try:
        confirmation = json.loads(chemin.read_text(encoding="utf-8"))
        if type(confirmation["budget_max_dh"]) is not int or confirmation["budget_max_dh"] != 0:
            raise ValueError("Budget différent de zéro.")
        cles = {"gemini": configuration.get("GEMINI_API_KEY") or configuration.get("GOOGLE_API_KEY"),
                "groq": configuration.get("GROQ_API_KEY")}
        limites = {}
        for fournisseur, modele in modeles.items():
            fiche = confirmation[fournisseur]
            cle = cles[fournisseur]
            if (fiche["offre_gratuite_confirmee"] is not True or fiche["facturation_active"] is not False
                    or fiche["credits_payants_utilises"] is not False or fiche["modele"] != modele or not cle
                    or fiche["empreinte_cle"] != hashlib.sha256(cle.encode("utf-8")).hexdigest()):
                raise ValueError(f"Offre gratuite ou clé de {fournisseur} non confirmée.")
            quotas = fiche["quotas_gratuits"]
            for dimension in ("rpm", "tpm", "rpd"):
                if type(quotas[dimension]) is not int or quotas[dimension] <= 0:
                    raise ValueError(f"Quota gratuit {dimension} de {fournisseur} non confirmé.")
            tpd = quotas.get("tpd")
            if (fournisseur == "groq" or tpd is not None) and (type(tpd) is not int or tpd <= 0):
                raise ValueError(f"Quota quotidien de tokens de {fournisseur} non confirmé.")
            limites[fournisseur] = {"rpm": quotas["rpm"], "tpm": quotas["tpm"], "rpd": quotas["rpd"], "tpd": tpd}
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Budget 0 DH : confirmation locale des offres gratuites incomplète.") from exc
    return limites
