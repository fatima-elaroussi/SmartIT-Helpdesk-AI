"""Contrôle local des fichiers audio et transcription Groq sur autorisation."""

from dataclasses import dataclass, field, replace
from enum import StrEnum
from fractions import Fraction
from io import BytesIO
import logging
from os import getenv
from pathlib import PurePath
from time import perf_counter
from typing import BinaryIO
import wave

import av
from groq import (
    APIConnectionError, APIResponseValidationError, APIStatusError, APITimeoutError,
    DefaultHttpxClient, Groq,
)
import httpx
import numpy as np

from .assistance_hybride import AnalyseHybride, MoteurHybride
from .classification import description_suffisante
from .configuration import ConfigurationAudio
from .securite import proteger_texte


TAILLE_MAX_AUDIO_OCTETS = 10_000_000
DUREE_MAX_AUDIO_S = 120
AVIS_TRANSMISSION_AUDIO = (
    "L'enregistrement sera transmis à Groq, un fournisseur externe, pour être transcrit. "
    "Le masquage du texte intervient après cette transmission. Retirez de l'enregistrement "
    "les informations personnelles ou confidentielles avant de donner votre accord."
)

_FREQUENCE = 16_000
_RMS_MINIMAL = 32
_FORMATS = {".wav": "wav", ".mp3": "mp3", ".m4a": "mov"}
_VOCABULAIRE = (
    "Ticket de support informatique en français. VPN, Wi-Fi, DNS, Microsoft 365, Outlook. "
    "Conserver les noms techniques, les acronymes et les codes d’erreur prononcés."
)


class StatutAudio(StrEnum):
    TRANSCRIT = "transcrit"
    DESACTIVE = "desactive"
    AUTORISATION_REQUISE = "autorisation_requise"
    CLE_ABSENTE = "cle_absente"
    CONFIGURATION_NON_SURE = "configuration_non_sure"
    FORMAT_NON_PRIS_EN_CHARGE = "format_non_pris_en_charge"
    FICHIER_VIDE = "fichier_vide"
    TAILLE_DEPASSEE = "taille_depassee"
    DUREE_DEPASSEE = "duree_depassee"
    AUDIO_CORROMPU = "audio_corrompu"
    AUDIO_SILENCIEUX = "audio_silencieux"
    REPONSE_INVALIDE = "reponse_invalide"
    ERREUR_RESEAU = "erreur_reseau"
    DELAI_DEPASSE = "delai_depasse"
    DELAI_CONNEXION = "delai_connexion"
    DELAI_LECTURE = "delai_lecture"
    DELAI_ENVOI = "delai_envoi"
    DELAI_CONNEXION_DISPONIBLE = "delai_connexion_disponible"
    DELAI_HTTP = "delai_http"
    QUOTA_DEPASSE = "quota_depasse"
    AUTHENTIFICATION_INVALIDE = "authentification_invalide"
    ACCES_REFUSE = "acces_refuse"
    INDISPONIBLE = "indisponible"
    FORMAT_AUDIO_REFUSE = "format_audio_refuse"
    REQUETE_REFUSEE = "requete_refusee"


@dataclass(frozen=True)
class ResultatTranscription:
    statut: StatutAudio
    modele: str
    duree_traitement_s: float
    texte_transcrit: str | None = field(default=None, repr=False)
    duree_audio_s: float | None = None
    erreur: str | None = None
    code_http: int | None = None


@dataclass(frozen=True)
class AnalyseTranscription:
    texte_transcrit_initial: str = field(repr=False)
    texte_corrige: str = field(repr=False)
    analyse: AnalyseHybride
    motif_blocage_externe: str | None = None


_MESSAGES = {
    StatutAudio.DESACTIVE: "Service de transcription désactivé.",
    StatutAudio.AUTORISATION_REQUISE: AVIS_TRANSMISSION_AUDIO,
    StatutAudio.CLE_ABSENTE: "Configurer GROQ_API_KEY dans l'environnement du processus.",
    StatutAudio.CONFIGURATION_NON_SURE: "Désactiver les journaux de débogage du SDK Groq avant de transmettre l'audio.",
    StatutAudio.FORMAT_NON_PRIS_EN_CHARGE: "Fournir un fichier WAV, MP3 ou M4A contenant une seule piste audio.",
    StatutAudio.FICHIER_VIDE: "Le fichier ne contient aucun échantillon audio.",
    StatutAudio.TAILLE_DEPASSEE: "Le fichier dépasse 10 Mo.",
    StatutAudio.DUREE_DEPASSEE: "L'enregistrement dépasse 120 secondes.",
    StatutAudio.AUDIO_CORROMPU: "Fichier illisible, endommagé ou incompatible avec son extension.",
    StatutAudio.AUDIO_SILENCIEUX: "L'enregistrement est silencieux ou son niveau sonore est trop faible.",
    StatutAudio.REPONSE_INVALIDE: "Groq a renvoyé une transcription vide ou invalide.",
    StatutAudio.ERREUR_RESEAU: "Impossible de joindre le service de transcription Groq.",
    StatutAudio.DELAI_DEPASSE: "Délai de transcription Groq dépassé.",
    StatutAudio.DELAI_CONNEXION: "Délai dépassé lors de l’établissement de la connexion à Groq.",
    StatutAudio.DELAI_LECTURE: "Délai dépassé en attendant la réponse de Groq.",
    StatutAudio.DELAI_ENVOI: "Délai dépassé pendant l’envoi de l’audio à Groq.",
    StatutAudio.DELAI_CONNEXION_DISPONIBLE: "Délai dépassé en attendant une connexion réseau disponible.",
    StatutAudio.DELAI_HTTP: "La réponse HTTP signale un délai dépassé pour la requête Groq.",
    StatutAudio.QUOTA_DEPASSE: "Quota ou limite de débit Groq atteint.",
    StatutAudio.AUTHENTIFICATION_INVALIDE: "Authentification Groq refusée. Vérifiez la clé Groq.",
    StatutAudio.ACCES_REFUSE: "Accès à la transcription Groq refusé.",
    StatutAudio.INDISPONIBLE: "Le service de transcription Groq est indisponible.",
    StatutAudio.FORMAT_AUDIO_REFUSE: "Groq a refusé le format audio transmis.",
    StatutAudio.REQUETE_REFUSEE: "Groq a refusé la requête de transcription ou le modèle configuré.",
}

_DELAIS_TRANSPORT = {
    httpx.ConnectTimeout: StatutAudio.DELAI_CONNEXION,
    httpx.ReadTimeout: StatutAudio.DELAI_LECTURE,
    httpx.WriteTimeout: StatutAudio.DELAI_ENVOI,
    httpx.PoolTimeout: StatutAudio.DELAI_CONNEXION_DISPONIBLE,
}


class _RejetAudio(Exception):
    def __init__(self, statut: StatutAudio, *, code_http: int | None = None) -> None:
        message = _MESSAGES[statut]
        super().__init__(message if code_http is None else f"{message.removesuffix('.')} (HTTP {code_http}).")
        self.statut = statut
        self.code_http = code_http


def _lire_audio(fichier: bytes | BinaryIO) -> bytes:
    if isinstance(fichier, bytes):
        donnees = fichier
    else:
        try:
            donnees = fichier.read(TAILLE_MAX_AUDIO_OCTETS + 1)
        except (AttributeError, OSError, ValueError):
            raise _RejetAudio(StatutAudio.AUDIO_CORROMPU) from None
    if not isinstance(donnees, bytes):
        raise _RejetAudio(StatutAudio.AUDIO_CORROMPU)
    if not donnees:
        raise _RejetAudio(StatutAudio.FICHIER_VIDE)
    if len(donnees) > TAILLE_MAX_AUDIO_OCTETS:
        raise _RejetAudio(StatutAudio.TAILLE_DEPASSEE)
    return donnees


def _signature_valide(donnees: bytes, extension: str) -> bool:
    if extension == ".wav":
        entete = donnees[:4]
        if donnees[8:12] != b"WAVE" or entete not in (b"RIFF", b"RIFX", b"RF64"):
            return False
        endian = "big" if entete == b"RIFX" else "little"
        return entete == b"RF64" or int.from_bytes(donnees[4:8], endian) + 8 <= len(donnees)
    if extension == ".mp3":
        return donnees.startswith(b"ID3") or (len(donnees) >= 2 and donnees[0] == 0xFF and donnees[1] & 0xE0 == 0xE0)
    return len(donnees) >= 16 and donnees[4:8] == b"ftyp"


def _decoder_pcm(donnees: bytes, extension: str) -> bytes:
    if not _signature_valide(donnees, extension):
        raise _RejetAudio(StatutAudio.AUDIO_CORROMPU)
    options = {"protocol_whitelist": "none"}
    if extension == ".m4a":
        options["enable_drefs"] = "0"
    reecrire = av.AudioResampler(format="s16", layout="mono", rate=_FREQUENCE)
    pcm = bytearray()
    duree_decodee = Fraction(0)
    # Les octets en mémoire sont la seule entrée autorisée par le décodeur.
    with av.logging.Capture(), BytesIO(donnees) as entree, av.open(
        entree, mode="r", format=_FORMATS[extension], container_options=options,
    ) as conteneur:
        if len(conteneur.streams.audio) != 1 or any(
            not video.disposition & av.stream.Disposition.attached_pic for video in conteneur.streams.video
        ):
            raise _RejetAudio(StatutAudio.FORMAT_NON_PRIS_EN_CHARGE)
        piste = conteneur.streams.audio[0]
        if extension == ".mp3" and piste.codec_context.codec.name not in {"mp3", "mp3float"}:
            raise _RejetAudio(StatutAudio.AUDIO_CORROMPU)
        piste.codec_context.options = {"err_detect": "explode"}
        piste.codec_context.thread_count = 1
        for paquet in conteneur.demux(piste):
            if paquet.is_corrupt:
                raise _RejetAudio(StatutAudio.AUDIO_CORROMPU)
            for trame in paquet.decode():
                duree_decodee += Fraction(trame.samples, trame.sample_rate)
                if duree_decodee > DUREE_MAX_AUDIO_S:
                    raise _RejetAudio(StatutAudio.DUREE_DEPASSEE)
                for trame_pcm in reecrire.resample(trame):
                    pcm.extend(trame_pcm.to_ndarray().astype("<i2", copy=False).tobytes())
        for trame_pcm in reecrire.resample(None):
            pcm.extend(trame_pcm.to_ndarray().astype("<i2", copy=False).tobytes())
    return bytes(pcm)


def _preparer_wav(fichier: bytes | BinaryIO, nom_fichier: str) -> tuple[bytes, float]:
    extension = PurePath(nom_fichier).suffix.lower() if isinstance(nom_fichier, str) else ""
    if extension not in _FORMATS:
        raise _RejetAudio(StatutAudio.FORMAT_NON_PRIS_EN_CHARGE)
    try:
        pcm = _decoder_pcm(_lire_audio(fichier), extension)
    except (av.error.FFmpegError, ValueError, ZeroDivisionError):
        raise _RejetAudio(StatutAudio.AUDIO_CORROMPU) from None
    if not pcm:
        raise _RejetAudio(StatutAudio.FICHIER_VIDE)
    duree = len(pcm) / (2 * _FREQUENCE)
    if duree > DUREE_MAX_AUDIO_S:
        raise _RejetAudio(StatutAudio.DUREE_DEPASSEE)
    energie = np.square(np.frombuffer(pcm, dtype="<i2"), dtype=np.float64).mean()
    if energie < _RMS_MINIMAL**2:
        raise _RejetAudio(StatutAudio.AUDIO_SILENCIEUX)
    with BytesIO() as sortie:
        with wave.open(sortie, "wb") as wav:
            wav.setparams((1, 2, _FREQUENCE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        return sortie.getvalue(), duree


def _statut_http(code: int) -> StatutAudio:
    if code == 401:
        return StatutAudio.AUTHENTIFICATION_INVALIDE
    if code == 403:
        return StatutAudio.ACCES_REFUSE
    if code == 415:
        return StatutAudio.FORMAT_AUDIO_REFUSE
    if code == 429:
        return StatutAudio.QUOTA_DEPASSE
    if code in (408, 504):
        return StatutAudio.DELAI_HTTP
    if code >= 500:
        return StatutAudio.INDISPONIBLE
    return StatutAudio.REQUETE_REFUSEE


def _transcrire_wav(wav: bytes, cle: str, configuration: ConfigurationAudio) -> str:
    try:
        with DefaultHttpxClient(follow_redirects=False) as transport, Groq(
            api_key=cle, base_url="https://api.groq.com", timeout=configuration.delai_attente_ms / 1000,
            max_retries=0, http_client=transport,
        ) as client:
            reponse = client.audio.transcriptions.create(
                file=("ticket.wav", wav, "audio/wav"), model=configuration.modele, language="fr",
                response_format="json", temperature=0.0, prompt=_VOCABULAIRE,
            )
    except APITimeoutError as erreur:
        statut = _DELAIS_TRANSPORT.get(type(erreur.__cause__), StatutAudio.DELAI_DEPASSE)
        raise _RejetAudio(statut) from None
    except APIConnectionError:
        raise _RejetAudio(StatutAudio.ERREUR_RESEAU) from None
    except APIStatusError as erreur:
        code = erreur.status_code
        raise _RejetAudio(_statut_http(code), code_http=code) from None
    except (APIResponseValidationError, ValueError):
        raise _RejetAudio(StatutAudio.REPONSE_INVALIDE) from None
    texte = getattr(reponse, "text", None)
    if not isinstance(texte, str) or not any(caractere.isalnum() for caractere in texte):
        raise _RejetAudio(StatutAudio.REPONSE_INVALIDE)
    return texte


def transcrire_audio(
    fichier: bytes | BinaryIO,
    nom_fichier: str,
    configuration: ConfigurationAudio = ConfigurationAudio(),
    *,
    autorisation_externe: bool = False,
) -> ResultatTranscription:
    """Transcrit le contenu en français après validation locale et consentement à Groq."""
    debut = perf_counter()
    duree_audio = None
    try:
        if configuration.active is not True:
            raise _RejetAudio(StatutAudio.DESACTIVE)
        if autorisation_externe is not True:
            raise _RejetAudio(StatutAudio.AUTORISATION_REQUISE)
        if logging.getLogger("groq._base_client").isEnabledFor(logging.DEBUG):
            raise _RejetAudio(StatutAudio.CONFIGURATION_NON_SURE)
        cle = (getenv("GROQ_API_KEY") or "").strip()
        if not cle:
            raise _RejetAudio(StatutAudio.CLE_ABSENTE)
        wav, duree_audio = _preparer_wav(fichier, nom_fichier)
        texte = _transcrire_wav(wav, cle, configuration)
    except _RejetAudio as rejet:
        return ResultatTranscription(
            rejet.statut, configuration.modele, perf_counter() - debut,
            duree_audio_s=duree_audio, erreur=str(rejet), code_http=rejet.code_http,
        )
    return ResultatTranscription(
        StatutAudio.TRANSCRIT, configuration.modele, perf_counter() - debut,
        texte_transcrit=texte, duree_audio_s=duree_audio,
    )


def analyser_transcription(
    transcription: ResultatTranscription,
    texte_corrige: str,
    *,
    moteur: MoteurHybride,
    confirmation_utilisateur: bool = False,
    impact: str | None = None,
    urgence: str | None = None,
) -> AnalyseTranscription:
    """Analyse une transcription relue et conserve les deux versions du texte en mémoire."""
    if confirmation_utilisateur is not True:
        raise ValueError("Confirmer la transcription avant de lancer l'analyse.")
    if transcription.statut != StatutAudio.TRANSCRIT or transcription.texte_transcrit is None:
        raise ValueError("Une transcription réussie est nécessaire pour lancer l'analyse.")
    if not description_suffisante(texte_corrige):
        raise ValueError("La transcription confirmée doit décrire suffisamment l'incident.")

    protege = proteger_texte(texte_corrige)
    if protege.texte is None:
        moteur = replace(moteur, configuration_gemini=replace(
            moteur.configuration_gemini, classification_active=False, assistance_active=False,
        ))
    analyse = moteur.analyser(protege.texte or texte_corrige, impact=impact, urgence=urgence)
    return AnalyseTranscription(transcription.texte_transcrit, texte_corrige, analyse, protege.motif or None)
