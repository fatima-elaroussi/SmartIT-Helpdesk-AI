"""Vérification manuelle de Gemini avec deux opérations sur un ticket fictif."""

import argparse

from modules.assistance_hybride import rechercher_fiches_candidates
from modules.configuration import ConfigurationGemini
from modules.gemini_v2 import DiagnosticGemini, StatutGemini, classifier_zero_shot, generer_assistance_rag


def _afficher_diagnostic(diagnostic: DiagnosticGemini) -> None:
    statut = diagnostic.statut_google or "statut Google absent"
    print(f"HTTP {diagnostic.code_http} ({statut})")
    if diagnostic.message:
        print(diagnostic.message)
    if diagnostic.parametres_rejetes:
        print(f"Paramètres rejetés : {', '.join(diagnostic.parametres_rejetes)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoriser-appels-gemini", action="store_true", help="Autorise des requêtes réseau réelles.")
    parser.add_argument("--modele", required=True, help="Identifiant d’un modèle accessible sur votre compte.")
    parser.add_argument("--service", choices=("classification", "assistance", "les-deux"), default="les-deux")
    args = parser.parse_args(argv)
    if not args.autoriser_appels_gemini:
        parser.error("L'option --autoriser-appels-gemini est requise pour lancer ce test réel.")
    if not args.modele.strip():
        parser.error("Un identifiant de modèle explicite est requis.")

    configuration = ConfigurationGemini(
        modele=args.modele,
        classification_active=args.service in {"classification", "les-deux"},
        assistance_active=args.service in {"assistance", "les-deux"},
        tentatives_max=1,
    )
    ticket = "Le VPN Windows affiche l'erreur 809 lors de la connexion."
    reussi = True
    if configuration.classification_active:
        avis = classifier_zero_shot(ticket, configuration, observer_erreur=_afficher_diagnostic)
        print(f"Classification : {avis.statut.value}, catégorie : {avis.categorie or 'aucune'}")
        reussi &= avis.statut == StatutGemini.PROPOSITION
    if configuration.assistance_active:
        recherche = rechercher_fiches_candidates(ticket)
        aide = generer_assistance_rag(ticket, recherche, configuration, observer_erreur=_afficher_diagnostic)
        ids = ", ".join(source.kb_id for source in aide.sources_utilisees) or "aucune"
        print(f"Assistance : {aide.statut.value}, fiches citées : {ids}")
        reussi &= aide.statut == StatutGemini.PROPOSITION
    return 0 if reussi else 1


if __name__ == "__main__":
    raise SystemExit(main())
