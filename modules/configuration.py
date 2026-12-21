"""Configuration locale de la classification et des services externes SmartIT."""

from dataclasses import dataclass
from enum import StrEnum
from os import getenv
from pathlib import Path


RACINE_PROJET = Path(__file__).resolve().parents[1]
DOSSIER_MODELES = RACINE_PROJET / "modeles"
DOSSIER_EXPERIMENTAL = DOSSIER_MODELES / "experimental_v2"
VERSION_EXPERIMENTALE = "v2-exp-001"
NOM_MODELE_CATEGORIE = "modele_categorie.joblib"
MODELE_CATEGORIE_HISTORIQUE = DOSSIER_MODELES / NOM_MODELE_CATEGORIE
MODELE_PRIORITE_HISTORIQUE = DOSSIER_MODELES / "modele_priorite.joblib"
MODELE_CATEGORIE_EXPERIMENTAL = (
    DOSSIER_EXPERIMENTAL / VERSION_EXPERIMENTALE / NOM_MODELE_CATEGORIE
)

CATEGORIES = (
    "Accès et mots de passe",
    "Impression",
    "Logiciels et applications",
    "Matériel",
    "Messagerie",
    "Réseau et VPN",
)
SEUIL_HISTORIQUE = 0.60
SEUIL_EXPERIMENTAL = 0.60
SEUIL_COMPARAISON = 0.70
DELAI_GEMINI_MIN_MS = 10_000
DELAI_GEMINI_DEFAUT_MS = 15_000
MODELE_VISION_DEFAUT = "gemini-3.5-flash-lite"
MODELE_AUDIO_DEFAUT = "whisper-large-v3"
DELAI_AUDIO_DEFAUT_MS = 30_000


class ModeClassification(StrEnum):
    HISTORIQUE = "historique"
    EXPERIMENTAL = "experimental"


@dataclass(frozen=True)
class ConfigurationClassification:
    mode: ModeClassification = ModeClassification.HISTORIQUE
    seuil_confiance: float = SEUIL_EXPERIMENTAL
    gemini_active: bool = False
    chemin_modele_categorie: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", ModeClassification(self.mode))
        if not 0 <= self.seuil_confiance <= 1:
            raise ValueError("Le seuil de confiance doit être compris entre 0 et 1.")

    @property
    def modele_actif(self) -> Path:
        if self.chemin_modele_categorie is not None:
            return Path(self.chemin_modele_categorie).resolve()
        if self.mode == ModeClassification.EXPERIMENTAL:
            return MODELE_CATEGORIE_EXPERIMENTAL
        return MODELE_CATEGORIE_HISTORIQUE


@dataclass(frozen=True)
class ConfigurationGemini:
    modele: str | None = None
    classification_active: bool = False
    assistance_active: bool = False
    delai_attente_ms: int = DELAI_GEMINI_DEFAUT_MS
    tentatives_max: int = 2
    vision_active: bool = False
    modele_vision: str = MODELE_VISION_DEFAUT

    def __post_init__(self) -> None:
        if self.modele is not None:
            object.__setattr__(self, "modele", self.modele.strip() or None)
        if type(self.delai_attente_ms) is not int or self.delai_attente_ms < DELAI_GEMINI_MIN_MS:
            raise ValueError(f"Le délai Gemini doit être d'au moins {DELAI_GEMINI_MIN_MS} ms.")
        if type(self.tentatives_max) is not int or not 1 <= self.tentatives_max <= 3:
            raise ValueError("Configurer entre une et trois tentatives Gemini au total.")
        if not isinstance(self.modele_vision, str) or not self.modele_vision.strip():
            raise ValueError("Renseigner un identifiant de modèle Gemini Vision.")
        object.__setattr__(self, "modele_vision", self.modele_vision.strip())

    @classmethod
    def depuis_environnement(cls) -> "ConfigurationGemini":
        """Lit uniquement les options SmartIT dans l'environnement du processus."""
        try:
            delai = int(getenv("SMARTIT_GEMINI_DELAI_MS", str(DELAI_GEMINI_DEFAUT_MS)))
            tentatives = int(getenv("SMARTIT_GEMINI_TENTATIVES", "2"))
        except ValueError:
            raise ValueError("Le délai et le nombre de tentatives Gemini doivent être des entiers.") from None
        return cls(
            modele=getenv("SMARTIT_GEMINI_MODELE"),
            classification_active=getenv("SMARTIT_GEMINI_CLASSIFICATION_ACTIVE") == "1",
            assistance_active=getenv("SMARTIT_GEMINI_ASSISTANCE_ACTIVE") == "1",
            delai_attente_ms=delai,
            tentatives_max=tentatives,
            vision_active=getenv("SMARTIT_GEMINI_VISION_ACTIVE") == "1",
            modele_vision=getenv("SMARTIT_GEMINI_MODELE_VISION", MODELE_VISION_DEFAUT),
        )


@dataclass(frozen=True)
class ConfigurationAudio:
    active: bool = False
    modele: str = MODELE_AUDIO_DEFAUT
    delai_attente_ms: int = DELAI_AUDIO_DEFAUT_MS

    def __post_init__(self) -> None:
        if not isinstance(self.modele, str) or not self.modele.strip():
            raise ValueError("Renseigner un identifiant de modèle audio Groq.")
        object.__setattr__(self, "modele", self.modele.strip())
        if type(self.delai_attente_ms) is not int or self.delai_attente_ms < 1:
            raise ValueError("Le délai audio doit être un entier positif en millisecondes.")

    @classmethod
    def depuis_environnement(cls) -> "ConfigurationAudio":
        """Charge les options audio du processus sans conserver la clé API."""
        try:
            delai = int(getenv("SMARTIT_AUDIO_DELAI_MS", str(DELAI_AUDIO_DEFAUT_MS)))
        except ValueError:
            raise ValueError("Le délai audio doit être un entier en millisecondes.") from None
        return cls(
            active=getenv("SMARTIT_AUDIO_ACTIVE") == "1",
            modele=getenv("SMARTIT_AUDIO_MODELE", MODELE_AUDIO_DEFAUT),
            delai_attente_ms=delai,
        )
