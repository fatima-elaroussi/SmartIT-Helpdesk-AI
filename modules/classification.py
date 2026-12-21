"""Chargement et inférence locale des classifieurs SmartIT."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV

from .configuration import (
    CATEGORIES,
    MODELE_PRIORITE_HISTORIQUE,
    SEUIL_HISTORIQUE,
    ConfigurationClassification,
    ModeClassification,
)
from .priorite import A_VERIFIER, PRIORITES


class ErreurModele(RuntimeError):
    """Le classifieur ne peut pas être chargé ou interrogé."""


class DescriptionInsuffisante(ValueError):
    """Le texte ne fournit pas un minimum de contenu exploitable."""


def description_suffisante(texte: str | None) -> bool:
    return (
        isinstance(texte, str)
        and sum(c.isalnum() for c in texte) >= 3
        and any(c.isalpha() for c in texte)
    )

def nettoyer_texte(texte: str) -> str:
    """Reproduit le prétraitement des deux modèles historiques."""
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


def _charger_artifact(
    chemin: Path,
    classes_attendues: tuple[str, ...],
    empreinte_attendue: str | None = None,
) -> tuple[Any, str]:
    try:
        octets = chemin.read_bytes()
        empreinte = sha256(octets).hexdigest()
        if empreinte_attendue is not None and empreinte != empreinte_attendue:
            raise ErreurModele(f"Empreinte invalide pour {chemin.name}.")
        modele = joblib.load(BytesIO(octets))
        classes = tuple(str(classe) for classe in modele.classes_)
        if len(classes) != len(classes_attendues) or set(classes) != set(classes_attendues):
            raise ErreurModele(f"Classes inattendues dans {chemin.name}.")
        if not callable(getattr(modele, "predict_proba", None)):
            raise ErreurModele(f"Probabilités indisponibles dans {chemin.name}.")
    except ErreurModele:
        raise
    except FileNotFoundError as exc:
        raise ErreurModele(f"Fichier du modèle introuvable ({chemin.name}).") from exc
    except PermissionError as exc:
        raise ErreurModele(f"Le fichier du modèle n’est pas lisible ({chemin.name}).") from exc
    except Exception as exc:
        raise ErreurModele(f"Impossible de charger {chemin.name}.") from exc
    return modele, empreinte


def _probabilites(modele: Any, texte: str) -> dict[str, float]:
    try:
        classes = tuple(str(classe) for classe in modele.classes_)
        probas = np.asarray(modele.predict_proba([texte]), dtype=float)
    except Exception as exc:
        raise ErreurModele("Le calcul des probabilités a échoué.") from exc
    if (
        probas.shape != (1, len(classes))
        or not np.isfinite(probas).all()
        or (probas < 0).any()
        or (probas > 1).any()
        or not np.isclose(probas.sum(), 1, rtol=0, atol=1e-8)
    ):
        raise ErreurModele("Le modèle a renvoyé des probabilités invalides.")
    return dict(zip(classes, map(float, probas[0])))


@dataclass(frozen=True)
class PropositionCategorie:
    categorie: str
    confiance: float


@dataclass(frozen=True)
class ModeleCategorie:
    classifieur: Any
    mode: ModeClassification
    version_modele: str
    calibration: str | None

    def probabilites(self, texte: str) -> dict[str, float]:
        """Donne les probabilités dans l'ordre des classes du classifieur."""
        if not description_suffisante(texte):
            raise DescriptionInsuffisante("Description vide ou insuffisante.")
        corps = nettoyer_texte(texte) if self.mode == ModeClassification.HISTORIQUE else texte
        if not description_suffisante(corps):
            raise DescriptionInsuffisante("Description insuffisante après nettoyage historique.")
        return _probabilites(self.classifieur, corps)

    def top_categories(self, texte: str) -> tuple[PropositionCategorie, ...]:
        """Renvoie les trois catégories les plus probables, gagnante incluse."""
        probas = self.probabilites(texte)
        classement = sorted(probas.items(), key=lambda item: item[1], reverse=True)
        return tuple(PropositionCategorie(*item) for item in classement[:3])

    def predire(self, texte: str) -> PropositionCategorie:
        return self.top_categories(texte)[0]


@lru_cache(maxsize=8)
def _charger_categorie(chemin: Path, mode: ModeClassification) -> ModeleCategorie:
    if mode == ModeClassification.HISTORIQUE:
        modele, empreinte = _charger_artifact(chemin, CATEGORIES)
        return ModeleCategorie(modele, mode, f"historique-{empreinte[:12]}", None)

    try:
        metadonnees = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
        nom_version = metadonnees["version_modele"]
        empreinte = metadonnees["sha256_modele"]
        calibration = metadonnees["calibration"]["methode"]
        classes = metadonnees["classes"]
        version_sklearn = metadonnees["versions"]["scikit-learn"]
        if not all(isinstance(x, str) and x for x in (nom_version, empreinte, calibration)):
            raise ValueError("Version, empreinte ou calibration invalide.")
    except FileNotFoundError as exc:
        raise ErreurModele(f"Métadonnées du modèle expérimental introuvables ({chemin.with_suffix('.json').name}).") from exc
    except PermissionError as exc:
        raise ErreurModele(
            f"Accès en lecture refusé aux métadonnées du modèle expérimental ({chemin.with_suffix('.json').name})."
        ) from exc
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ErreurModele(f"Métadonnées expérimentales invalides pour {chemin.name}.") from exc
    version_installee = version("scikit-learn")
    if version_sklearn != version_installee:
        raise ErreurModele(
            f"Le modèle {nom_version} exige scikit-learn {version_sklearn} ({version_installee} installée)."
        )
    modele, _ = _charger_artifact(chemin, CATEGORIES, empreinte)
    if list(map(str, modele.classes_)) != classes:
        raise ErreurModele(f"L'ordre des classes diffère des métadonnées de {nom_version}.")
    if not isinstance(modele, CalibratedClassifierCV) or modele.method != calibration:
        raise ErreurModele(f"La calibration diffère des métadonnées de {nom_version}.")
    return ModeleCategorie(modele, mode, nom_version, calibration)


def charger_modele_categorie(configuration: ConfigurationClassification) -> ModeleCategorie:
    """Charge le modèle actif de la configuration locale."""
    return _charger_categorie(configuration.modele_actif, configuration.mode)


@lru_cache(maxsize=1)
def _charger_priorite(chemin: Path) -> Any:
    return _charger_artifact(chemin, PRIORITES)[0]


def predire_priorite_historique(texte: str) -> tuple[str, float]:
    """Donne le repère ML de priorité utilisé par le prototype."""
    if not description_suffisante(texte):
        raise DescriptionInsuffisante("Description vide ou insuffisante.")
    corps = nettoyer_texte(texte)
    if not description_suffisante(corps):
        raise DescriptionInsuffisante("Description insuffisante pour le modèle de priorité.")
    probas = _probabilites(_charger_priorite(MODELE_PRIORITE_HISTORIQUE), corps)
    priorite = max(probas, key=probas.__getitem__)
    return priorite, probas[priorite]


def classer_ticket(texte: str) -> dict:
    """Conserve la signature et les cinq champs utilisés par Streamlit."""
    categorie, confiance_cat = A_VERIFIER, 0.0
    priorite, confiance_prio = A_VERIFIER, 0.0
    if description_suffisante(texte):
        try:
            prediction = charger_modele_categorie(ConfigurationClassification()).predire(texte)
            categorie, confiance_cat = prediction.categorie, prediction.confiance
        except (ErreurModele, DescriptionInsuffisante):
            pass
        try:
            priorite, confiance_prio = predire_priorite_historique(texte)
        except (ErreurModele, DescriptionInsuffisante):
            pass

    return {
        "categorie": categorie,
        "confiance_categorie": confiance_cat,
        "priorite": priorite,
        "confiance_priorite": confiance_prio,
        "a_verifier": confiance_cat < SEUIL_HISTORIQUE,
    }
