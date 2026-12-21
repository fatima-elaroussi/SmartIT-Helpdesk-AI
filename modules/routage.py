"""Décision de routage locale et enregistrement explicite de l'arbitrage."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from enum import StrEnum

from .classification import (
    DescriptionInsuffisante,
    ErreurModele,
    PropositionCategorie,
    charger_modele_categorie,
    description_suffisante,
    predire_priorite_historique,
)
from .configuration import CATEGORIES, ConfigurationClassification
from .priorite import A_VERIFIER, PRIORITES, calculer_priorite


class DecisionRoutage(StrEnum):
    ML_ACCEPTE = "ML accepté"
    GEMINI_RECOMMANDE = "Gemini recommandé"
    VALIDATION_HUMAINE = "Validation humaine nécessaire"


class StatutValidation(StrEnum):
    A_VALIDER = "À valider"
    VALIDE_TECHNICIEN = "Validé par un technicien"


@dataclass(frozen=True)
class ResultatClassification:
    seuil_utilise: float
    decision_routage: DecisionRoutage
    motif_routage: str
    categorie_ml: str | None = None
    confiance_ml: float | None = None
    categories_alternatives: tuple[PropositionCategorie, ...] = ()
    version_modele: str | None = None
    categorie_gemini: str | None = None
    categorie_proposee: str | None = None
    impact: str | None = None
    urgence: str | None = None
    priorite_ml: str | None = None
    priorite_metier: str = A_VERIFIER
    motif_priorite_ml: str | None = None
    statut_validation: StatutValidation = StatutValidation.A_VALIDER
    categorie_validee: str | None = None
    priorite_finale: str | None = None
    technicien: str | None = None

    def en_dict(self) -> dict:
        """Expose les valeurs du résultat pour un appelant ou un journal local."""
        return asdict(self)


def decider_routage(
    confiance: float | None,
    seuil: float,
    *,
    gemini_active: bool,
    gemini_disponible: bool,
) -> tuple[DecisionRoutage, str]:
    if confiance is None or not 0 <= confiance <= 1:
        return DecisionRoutage.VALIDATION_HUMAINE, "Confiance ML indisponible."
    if confiance >= seuil:
        return DecisionRoutage.ML_ACCEPTE, "Confiance ML au moins égale au seuil."
    if gemini_active and gemini_disponible:
        return DecisionRoutage.GEMINI_RECOMMANDE, "Confiance ML sous le seuil, deuxième avis recommandé."
    return DecisionRoutage.VALIDATION_HUMAINE, "Confiance ML sous le seuil, Gemini inactif ou indisponible."


def _consulter_service(
    resultat: ResultatClassification,
    texte: str,
    service_gemini: Callable[[str], str | None],
) -> ResultatClassification:
    """Interroge uniquement l'adaptateur explicitement fourni par l'appelant."""
    try:
        reponse = service_gemini(texte)
    except Exception:
        return appliquer_avis_gemini(
            resultat, None, motif_absence="Gemini indisponible, suggestion ML conservée.",
        )
    categorie = reponse.strip() if isinstance(reponse, str) else None
    return appliquer_avis_gemini(resultat, categorie)


def appliquer_avis_gemini(
    resultat: ResultatClassification,
    categorie: str | None,
    *,
    motif_absence: str = "Catégorie Gemini absente ou non reconnue, suggestion ML conservée.",
) -> ResultatClassification:
    """Consigne le deuxième avis et laisse la décision au technicien."""
    if categorie not in CATEGORIES:
        return replace(
            resultat, decision_routage=DecisionRoutage.VALIDATION_HUMAINE,
            motif_routage=motif_absence,
        )
    comparaison = "Concordance" if categorie == resultat.categorie_ml else "Désaccord"
    return replace(
        resultat, categorie_gemini=categorie, decision_routage=DecisionRoutage.VALIDATION_HUMAINE,
        motif_routage=f"{comparaison} entre ML et Gemini, avis présentés au technicien.",
    )


@dataclass(frozen=True)
class MoteurClassification:
    configuration: ConfigurationClassification = ConfigurationClassification()

    def analyser(
        self,
        texte: str,
        *,
        impact: str | None = None,
        urgence: str | None = None,
        gemini_disponible: bool = False,
        service_gemini: Callable[[str], str | None] | None = None,
    ) -> ResultatClassification:
        """Analyse un ticket et appelle un service seulement s'il est fourni et recommandé."""
        resultat = ResultatClassification(
            seuil_utilise=self.configuration.seuil_confiance,
            decision_routage=DecisionRoutage.VALIDATION_HUMAINE,
            motif_routage="Description vide ou insuffisante.",
            impact=impact, urgence=urgence, priorite_metier=calculer_priorite(impact, urgence),
        )
        if not description_suffisante(texte):
            return resultat

        try:
            priorite, _ = predire_priorite_historique(texte)
            resultat = replace(resultat, priorite_ml=priorite)
        except (ErreurModele, DescriptionInsuffisante) as exc:
            resultat = replace(resultat, motif_priorite_ml=str(exc))

        try:
            modele = charger_modele_categorie(self.configuration)
            resultat = replace(resultat, version_modele=modele.version_modele)
            categorie, *alternatives = modele.top_categories(texte)
        except (ErreurModele, DescriptionInsuffisante) as exc:
            return replace(resultat, motif_routage=str(exc))

        decision, motif = decider_routage(
            categorie.confiance, resultat.seuil_utilise,
            gemini_active=self.configuration.gemini_active,
            gemini_disponible=gemini_disponible or service_gemini is not None,
        )
        resultat = replace(
            resultat, categorie_ml=categorie.categorie, categorie_proposee=categorie.categorie,
            confiance_ml=categorie.confiance, categories_alternatives=tuple(alternatives),
            decision_routage=decision, motif_routage=motif,
        )
        if decision == DecisionRoutage.GEMINI_RECOMMANDE and service_gemini is not None:
            return _consulter_service(resultat, texte, service_gemini)
        return resultat


def valider_par_technicien(
    resultat: ResultatClassification,
    *,
    technicien: str,
    categorie: str,
    priorite: str,
) -> ResultatClassification:
    """Enregistre une décision fournie explicitement par le technicien."""
    if not isinstance(technicien, str) or not technicien.strip():
        raise ValueError("Identifier le technicien qui valide le ticket.")
    if categorie not in CATEGORIES or priorite not in PRIORITES:
        raise ValueError("La catégorie et la priorité finales doivent être renseignées.")
    return replace(
        resultat, categorie_validee=categorie, priorite_finale=priorite,
        technicien=technicien.strip(), statut_validation=StatutValidation.VALIDE_TECHNICIEN,
    )
