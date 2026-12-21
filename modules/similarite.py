"""Recherche TF-IDF locale dans la base de connaissances SmartIT."""

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
import re
from urllib.parse import urlsplit

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .configuration import CATEGORIES, RACINE_PROJET


BASE_HISTORIQUE = RACINE_PROJET / "data/base_solutions.csv"
BASE_CONNAISSANCES = RACINE_PROJET / "data/knowledge/base_solutions_v2.csv"
TOP_K_RAG = 3
SEUIL_RAG = 0.20
_CODE_ERREUR = re.compile(
    r"\b(?:code(?:\s+d['’]erreur)?|erreur|error(?:\s+code)?)(?:\s*[:#]\s*|\s+)"
    r"(0x[0-9a-f]+|[0-9]{3,}|[a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)(?![\w-]|\.[a-z0-9])",
    re.IGNORECASE,
)
_SEPARATEURS_PASSAGES = re.compile(r"(?<=[.!?])\s+|[\r\n;]+")


def _codes_erreur(texte: str) -> frozenset[str]:
    return frozenset(m.group(1).casefold() for m in _CODE_ERREUR.finditer(texte))


class EtatRecherche(StrEnum):
    RESULTATS = "resultats"
    REQUETE_VIDE = "requete_vide"
    AUCUNE_FICHE_PERTINENTE = "aucune_fiche_pertinente"
    BASE_VIDE = "base_vide"
    BASE_INDISPONIBLE = "base_indisponible"


class ErreurBaseConnaissances(ValueError):
    """La base ne respecte pas le contrat des fiches."""


@dataclass(frozen=True)
class FicheConnaissance:
    kb_id: str
    categorie: str
    titre: str
    description_probleme: str
    symptomes: str
    mots_cles: str
    solution: str
    precautions: str
    source_url: str
    source_organisation: str
    date_consultation: str
    version: str
    statut_validation: str
    ligne_historique: int | None = None
    verification_source: str = ""

    def texte_indexe(self) -> str:
        return " ".join((self.titre, self.description_probleme, self.symptomes, self.mots_cles))


CHAMPS_REQUIS = tuple(
    c for c in FicheConnaissance.__dataclass_fields__ if c not in {"ligne_historique", "verification_source"}
)


@dataclass(frozen=True)
class FichePertinente:
    fiche: FicheConnaissance
    score: float
    score_sur_passage_erreur: bool = False

    def en_dict(self) -> dict:
        return {
            **asdict(self.fiche), "score": self.score, "score_sur_passage_erreur": self.score_sur_passage_erreur,
        }


@dataclass(frozen=True)
class ResultatRecherche:
    etat: EtatRecherche
    fiches: tuple[FichePertinente, ...] = ()
    filtre_categorie: str | None = None
    motif: str = ""

    def en_dict(self) -> dict:
        return {
            "etat": self.etat.value,
            "fiches": [x.en_dict() for x in self.fiches],
            "filtre_categorie": self.filtre_categorie,
            "motif": self.motif,
        }


def charger_base_connaissances(chemin: Path = BASE_CONNAISSANCES) -> tuple[FicheConnaissance, ...]:
    with Path(chemin).open(encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.DictReader(fichier, strict=True)
        if lecteur.fieldnames is None:
            return ()
        if len(set(lecteur.fieldnames)) != len(lecteur.fieldnames):
            raise ErreurBaseConnaissances("Colonnes dupliquées dans la base.")
        manquants = set(CHAMPS_REQUIS) - set(lecteur.fieldnames)
        if manquants:
            raise ErreurBaseConnaissances(f"Colonnes manquantes : {', '.join(sorted(manquants))}.")
        fiches, identifiants = [], set()
        for ligne in lecteur:
            contexte = f"Ligne CSV {lecteur.line_num}"
            if None in ligne or any(ligne[c] is None or not ligne[c].strip() for c in CHAMPS_REQUIS):
                raise ErreurBaseConnaissances(f"{contexte} : champ obligatoire absent ou ligne mal formée.")
            champs = {c: ligne[c].strip() for c in CHAMPS_REQUIS}
            if champs["kb_id"] in identifiants or champs["categorie"] not in CATEGORIES:
                raise ErreurBaseConnaissances(f"{contexte} : identifiant dupliqué ou catégorie inconnue.")
            try:
                adresse = urlsplit(champs["source_url"])
                if adresse.scheme != "https" or not adresse.hostname or adresse.username or adresse.password:
                    raise ValueError("URL HTTPS attendue")
                date.fromisoformat(champs["date_consultation"])
                reference = (ligne.get("ligne_historique") or "").strip()
                historique = int(reference) if reference else None
                if historique is not None and historique < 1:
                    raise ValueError("Numéro historique positif attendu")
            except ValueError as exc:
                raise ErreurBaseConnaissances(f"{contexte} : référence de provenance invalide.") from exc
            identifiants.add(champs["kb_id"])
            fiches.append(FicheConnaissance(
                **champs, ligne_historique=historique,
                verification_source=(ligne.get("verification_source") or "").strip(),
            ))
    return tuple(fiches)


class IndexConnaissances:
    def __init__(self, fiches: Iterable[FicheConnaissance], representation: str = "mots"):
        options = {
            "mots": {"ngram_range": (1, 2)},
            "caracteres": {"analyzer": "char_wb", "ngram_range": (3, 5)},
        }
        if representation not in options:
            raise ValueError("La représentation doit être 'mots' ou 'caracteres'.")
        self.fiches = tuple(fiches)
        self.vectoriseur = TfidfVectorizer(strip_accents="unicode", sublinear_tf=True, **options[representation])
        textes = [f.texte_indexe() for f in self.fiches]
        self._codes_fiches = tuple(_codes_erreur(texte) for texte in textes)
        try:
            self.matrice = self.vectoriseur.fit_transform(textes) if textes else None
        except ValueError as exc:
            raise ErreurBaseConnaissances("La base n'offre aucun vocabulaire indexable.") from exc

    def rechercher(
        self,
        texte: str,
        *,
        top_k: int = TOP_K_RAG,
        seuil_min: float = SEUIL_RAG,
        categorie: str | None = None,
        categorie_certaine: bool = True,
        contextualiser_codes: bool = False,
    ) -> ResultatRecherche:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k doit être un entier positif.")
        if not 0 <= seuil_min <= 1:
            raise ValueError("Le seuil de similarité doit être compris entre 0 et 1.")
        filtre = categorie if categorie_certaine and categorie in CATEGORIES else None
        if not _requete_exploitable(texte):
            return ResultatRecherche(EtatRecherche.REQUETE_VIDE, filtre_categorie=filtre)
        if self.matrice is None:
            return ResultatRecherche(EtatRecherche.BASE_VIDE, filtre_categorie=filtre)
        requete = self.vectoriseur.transform([texte])
        if not requete.nnz:
            return ResultatRecherche(EtatRecherche.AUCUNE_FICHE_PERTINENTE, filtre_categorie=filtre)
        scores = cosine_similarity(requete, self.matrice)[0].clip(0, 1)
        scores_sur_passage = set()
        if contextualiser_codes:
            for passage in _SEPARATEURS_PASSAGES.split(texte):
                codes = _codes_erreur(passage)
                if not codes:
                    continue
                correspondances = [
                    i for i, codes_fiche in enumerate(self._codes_fiches)
                    if codes & codes_fiche and (filtre is None or self.fiches[i].categorie == filtre)
                ]
                if correspondances:
                    vecteur = self.vectoriseur.transform([passage])
                    similarites = cosine_similarity(vecteur, self.matrice[correspondances])[0].clip(0, 1)
                    for i, similarite in zip(correspondances, similarites, strict=True):
                        if similarite > scores[i]:
                            scores[i] = similarite
                            scores_sur_passage.add(i)
        candidats = sorted(
            (FichePertinente(f, float(s), i in scores_sur_passage) for i, (f, s) in enumerate(zip(self.fiches, scores))
             if s > 0 and s >= seuil_min and (filtre is None or f.categorie == filtre)),
            key=lambda resultat: (-resultat.score, resultat.fiche.kb_id),
        )
        etat = EtatRecherche.RESULTATS if candidats else EtatRecherche.AUCUNE_FICHE_PERTINENTE
        return ResultatRecherche(etat, tuple(candidats[:top_k]), filtre)


def _requete_exploitable(texte: str) -> bool:
    return isinstance(texte, str) and any(c.isalnum() for c in texte)


@lru_cache(maxsize=8)
def _index_connaissances(
    chemin: Path, representation: str, modification: int, taille: int
) -> IndexConnaissances:
    # Les attributs du fichier font partie de la clé du cache.
    return IndexConnaissances(charger_base_connaissances(chemin), representation)


def rechercher_fiches(
    texte: str,
    *,
    chemin: Path = BASE_CONNAISSANCES,
    representation: str = "mots",
    top_k: int = TOP_K_RAG,
    seuil_min: float = SEUIL_RAG,
    categorie: str | None = None,
    categorie_certaine: bool = True,
    contextualiser_codes: bool = False,
) -> ResultatRecherche:
    """Recherche locale. Le score cosinus exprime une proximité textuelle."""
    if not _requete_exploitable(texte):
        return ResultatRecherche(EtatRecherche.REQUETE_VIDE)
    try:
        chemin = Path(chemin).resolve()
        infos = chemin.stat()
        index = _index_connaissances(chemin, representation, infos.st_mtime_ns, infos.st_size)
    except (OSError, UnicodeError, csv.Error, ErreurBaseConnaissances):
        return ResultatRecherche(
            EtatRecherche.BASE_INDISPONIBLE, motif="La base ne peut pas être lue ou indexée."
        )
    return index.rechercher(
        texte, top_k=top_k, seuil_min=seuil_min,
        categorie=categorie, categorie_certaine=categorie_certaine, contextualiser_codes=contextualiser_codes,
    )


@lru_cache(maxsize=1)
def _index_historique():
    base = pd.read_csv(BASE_HISTORIQUE)
    vectoriseur = TfidfVectorizer(ngram_range=(1, 2))
    matrice = vectoriseur.fit_transform(base["probleme"])
    return base, vectoriseur, matrice


def trouver_similaires(texte: str, k: int = 3) -> pd.DataFrame:
    """Conserve le contrat historique de Streamlit et la référence d'évaluation."""
    base, vectoriseur, matrice_problemes = _index_historique()
    scores = cosine_similarity(vectoriseur.transform([texte]), matrice_problemes)[0]
    indices = scores.argsort()[::-1][:k]
    return base.iloc[indices].assign(score=scores[indices])
