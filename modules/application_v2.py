"""Orchestration d'une déclaration confirmée et mesure du recours à Gemini texte."""

from dataclasses import dataclass, field, replace
from os import getenv

from google.genai import errors

from .assistance_hybride import AnalyseHybride, MoteurHybride
from .audio import ResultatTranscription, StatutAudio, analyser_transcription
from .classification import description_suffisante
from .configuration import ConfigurationGemini
from .gemini_v2 import appeler_sdk
from .securite import proteger_texte
from .vision import ResultatVision, analyser_description_vision, caracteres_unicode_suspects


@dataclass(frozen=True)
class AnalyseDeclaration:
    texte_confirme: str = field(repr=False)
    analyse: AnalyseHybride
    statut_extraction: str | None
    reponses_gemini: int
    motif_blocage_externe: str | None = None
    motif_blocage_assistance: str | None = None


def cle_gemini_disponible() -> bool:
    return any((getenv(nom) or "").strip() for nom in ("GEMINI_API_KEY", "GOOGLE_API_KEY"))


def analyser_declaration(
    texte: str, *, modalite: str, impact: str | None, urgence: str | None,
    configuration: ConfigurationGemini,
    confirmation_utilisateur: bool,
    autorisation_gemini: bool = False,
    extraction: ResultatTranscription | ResultatVision | None = None,
    correction_manuelle_confirmee: bool = False,
) -> AnalyseDeclaration:
    if confirmation_utilisateur is not True:
        raise ValueError("Confirmer la description avant l'analyse.")
    if isinstance(extraction, ResultatVision) and modalite != "image":
        raise ValueError("Associer l'extraction Vision à une déclaration image.")
    if not description_suffisante(texte) or len(texte.strip()) > 4000:
        raise ValueError("Décrire l'incident en 4000 caractères au maximum.")
    suspects = caracteres_unicode_suspects(texte)
    if suspects:
        raise ValueError(f"Corriger les caractères Unicode suspects ({', '.join(suspects)}).")
    protege = proteger_texte(texte)
    if protege.texte is None:
        raise ValueError("Revoir les passages sensibles ou suspects dans la description.")

    gemini_configure = cle_gemini_disponible() and bool(configuration.modele)
    externe = autorisation_gemini is True and gemini_configure
    motif_assistance = None
    if configuration.assistance_active and not gemini_configure:
        motif_assistance = "Clé ou modèle Gemini manquant dans le processus Streamlit."
    elif configuration.assistance_active and not externe:
        motif_assistance = "Autorisation de traitement de la description absente pour cette analyse."
    options = replace(
        configuration, classification_active=externe and configuration.classification_active,
        assistance_active=externe and configuration.assistance_active,
    )
    reponses = 0

    def transport(configuration, systeme, contenu, schema):
        nonlocal reponses
        try:
            resultat = appeler_sdk(configuration, systeme, contenu, schema)
        except errors.APIError:
            reponses += 1
            raise
        else:
            reponses += 1
            return resultat

    moteur = MoteurHybride(configuration_gemini=options, transport_gemini=transport)
    statut = motif = None
    if modalite == "image" and isinstance(extraction, ResultatVision):
        suite = analyser_description_vision(
            extraction, texte, moteur=moteur, confirmation_utilisateur=True,
            correction_manuelle_confirmee=correction_manuelle_confirmee, impact=impact, urgence=urgence,
        )
        analyse = suite.analyse
        statut = "acceptee" if suite.extraction_validee_par_utilisateur else "rejetee"
        motif = suite.motif_blocage_externe
    elif modalite == "audio" and isinstance(extraction, ResultatTranscription) and extraction.statut == StatutAudio.TRANSCRIT:
        suite = analyser_transcription(
            extraction, texte, moteur=moteur, confirmation_utilisateur=True, impact=impact, urgence=urgence,
        )
        analyse = suite.analyse
        statut, motif = "acceptee", suite.motif_blocage_externe
    else:
        if modalite == "audio" and isinstance(extraction, ResultatTranscription):
            statut = "rejetee"
        analyse = moteur.analyser(protege.texte, impact=impact, urgence=urgence)
    return AnalyseDeclaration(texte, analyse, statut, reponses, motif, motif_assistance)
