"""Composition locale du moteur ML, des règles métier, du RAG et de Gemini V2."""

from dataclasses import asdict, dataclass, replace

from .configuration import ConfigurationClassification, ConfigurationGemini, ModeClassification
from .gemini_v2 import (
    AssistanceGemini,
    ClassificationGemini,
    TransportGemini,
    appeler_sdk,
    classifier_zero_shot,
    generer_assistance_rag,
)
from .routage import DecisionRoutage, MoteurClassification, ResultatClassification, appliquer_avis_gemini
from .similarite import ResultatRecherche, rechercher_fiches


def rechercher_fiches_candidates(texte: str, categorie_certaine: str | None = None) -> ResultatRecherche:
    """Recherche dans le ticket et ses passages portant un code attesté dans les fiches."""
    return rechercher_fiches(
        texte, representation="caracteres", seuil_min=0.30, top_k=3,
        categorie=categorie_certaine, categorie_certaine=categorie_certaine is not None,
        contextualiser_codes=True,
    )


@dataclass(frozen=True)
class AnalyseHybride:
    classification: ResultatClassification
    routage_initial: DecisionRoutage
    proposition_gemini: ClassificationGemini | None
    recherche_rag: ResultatRecherche
    assistance_proposee: AssistanceGemini

    def en_dict(self) -> dict:
        """Expose séparément les scores et avis pour le traitement local."""
        return {
            **self.classification.en_dict(),
            "routage_initial": self.routage_initial.value,
            "proposition_gemini": asdict(self.proposition_gemini) if self.proposition_gemini else None,
            "recherche_rag": self.recherche_rag.en_dict(),
            "assistance_proposee": self.assistance_proposee.en_dict(),
        }


@dataclass(frozen=True)
class MoteurHybride:
    configuration_ml: ConfigurationClassification = ConfigurationClassification(mode=ModeClassification.EXPERIMENTAL)
    configuration_gemini: ConfigurationGemini = ConfigurationGemini()
    transport_gemini: TransportGemini = appeler_sdk

    def analyser(self, texte: str, *, impact: str | None = None, urgence: str | None = None) -> AnalyseHybride:
        configuration_ml = replace(self.configuration_ml, gemini_active=self.configuration_gemini.classification_active)
        classification = MoteurClassification(configuration_ml).analyser(
            texte, impact=impact, urgence=urgence, gemini_disponible=bool(self.configuration_gemini.modele),
        )
        routage = classification.decision_routage
        categorie_certaine = classification.categorie_ml if routage == DecisionRoutage.ML_ACCEPTE else None
        recherche = rechercher_fiches_candidates(texte, categorie_certaine)

        avis = None
        if routage == DecisionRoutage.GEMINI_RECOMMANDE:
            avis = classifier_zero_shot(
                texte, self.configuration_gemini,
                categorie_ml=classification.categorie_ml, transport=self.transport_gemini,
            )
            classification = appliquer_avis_gemini(
                classification, avis.categorie,
                motif_absence=f"Aucune catégorie Gemini retenue ({avis.statut.value}). Suggestion ML conservée.",
            )

        assistance = generer_assistance_rag(texte, recherche, self.configuration_gemini, transport=self.transport_gemini)
        return AnalyseHybride(classification, routage, avis, recherche, assistance)
