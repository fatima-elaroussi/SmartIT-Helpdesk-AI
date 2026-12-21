"""Entraîne et exporte le candidat de catégorie du notebook 8."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from modules.configuration import (
    CATEGORIES,
    DOSSIER_EXPERIMENTAL,
    NOM_MODELE_CATEGORIE,
    RACINE_PROJET,
    VERSION_EXPERIMENTALE,
)


CORPUS = RACINE_PROJET / "data/processed/tickets_entrainement_v2_candidats.csv"
CIBLE = "categorie_candidate"
TF_IDF = {
    "analyzer": "char_wb", "ngram_range": [3, 5], "sublinear_tf": True,
    "lowercase": True, "strip_accents": None, "norm": "l2",
}
SVM = {"C": 0.5, "class_weight": None, "random_state": 42}
N_PLIS = 3
GRAINE_CALIBRATION = 342
VERSIONS_REQUISES = ("scikit-learn", "numpy", "scipy", "joblib", "pandas", "threadpoolctl")
ORIGINES_ENTRAINEMENT = {
    ("smartit_original", "train_historique"),
    ("it_ticket_triage", "train"),
}


def charger_corpus() -> tuple[pd.DataFrame, str]:
    octets = CORPUS.read_bytes()
    donnees = pd.read_csv(
        BytesIO(octets),
        dtype=str,
        keep_default_na=False,
        usecols=["ticket_id", "texte", "texte_fr", CIBLE, "group_id", "source", "partition_source"],
    )
    origine = set(zip(donnees["source"], donnees["partition_source"]))
    if origine != ORIGINES_ENTRAINEMENT:
        raise ValueError("Le corpus doit contenir seulement les deux sources d'entraînement V2.")
    for champ in ("ticket_id", "texte", "group_id"):
        if donnees[champ].str.strip().eq("").any():
            raise ValueError(f"Le corpus contient un champ {champ} vide.")
    if not donnees["ticket_id"].is_unique or set(donnees[CIBLE]) != set(CATEGORIES):
        raise ValueError("Identifiants dupliqués ou ensemble de catégories inattendu.")
    if not donnees["texte"].eq(donnees["texte_fr"]).all():
        raise ValueError("Le texte utilisé doit correspondre exactement au corps en français.")
    return donnees, sha256(octets).hexdigest()


def partitions_calibration(donnees: pd.DataFrame) -> tuple[list, list[dict]]:
    strategie = StratifiedGroupKFold(n_splits=N_PLIS, shuffle=True, random_state=GRAINE_CALIBRATION)
    partitions = list(strategie.split(donnees["texte"], donnees[CIBLE], donnees["group_id"]))
    bilan = []
    for pli, (i, j) in enumerate(partitions, 1):
        train, calibration = donnees.iloc[i], donnees.iloc[j]
        communs = set(train["group_id"]) & set(calibration["group_id"])
        if communs or any(set(part[CIBLE]) != set(CATEGORIES) for part in (train, calibration)):
            raise ValueError(f"Le sous-pli {pli} ne sépare pas les groupes ou manque de catégories.")
        bilan.append({
            "pli": pli,
            "tickets_entrainement": len(train),
            "tickets_calibration": len(calibration),
            "groupes_train": train["group_id"].nunique(),
            "groupes_calibration": calibration["group_id"].nunique(),
            "groupes_communs": len(communs),
            "sha256_ids_calibration": sha256(
                "\n".join(calibration["ticket_id"]).encode("utf-8")
            ).hexdigest(),
        })
    ordre_calibration = np.sort(np.concatenate([j for _, j in partitions]))
    if not np.array_equal(ordre_calibration, np.arange(len(donnees))):
        raise ValueError("Chaque ticket doit servir exactement une fois à la calibration hors pli.")
    return partitions, bilan


def _verifier_export_existant(dossier: Path, metadata: dict) -> None:
    chemin = dossier / NOM_MODELE_CATEGORIE
    enregistre = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
    empreinte = enregistre.pop("sha256_modele")
    if enregistre != metadata or sha256(chemin.read_bytes()).hexdigest() != empreinte:
        raise FileExistsError(f"Version {dossier.name} déjà utilisée avec un contenu différent.")


def entrainer_et_exporter(nom_version: str = VERSION_EXPERIMENTALE) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", nom_version):
        raise ValueError("Utiliser une version composée de lettres, chiffres, tirets ou underscores.")
    dossier = DOSSIER_EXPERIMENTAL / nom_version
    donnees, empreinte = charger_corpus()
    partitions, bilan = partitions_calibration(donnees)
    metadata = {
        "version_modele": nom_version,
        "statut": "expérimental",
        "statut_annotations": "catégories candidates, validation humaine non finalisée",
        "classes": list(CATEGORIES),
        "champ_texte": "texte (corps français brut, sans le nettoyage historique)",
        "champ_cible": CIBLE,
        "tf_idf": TF_IDF,
        "classifieur": {"type": "LinearSVC", **SVM},
        "calibration": {
            "methode": "sigmoid",
            "ensemble": False,
            "strategie": "StratifiedGroupKFold sur group_id",
            "n_splits": N_PLIS,
            "shuffle": True,
            "graine": GRAINE_CALIBRATION,
            "plis": bilan,
        },
        "donnees": {
            "fichier": CORPUS.relative_to(RACINE_PROJET).as_posix(),
            "sha256": empreinte,
            "sha256_ids": sha256("\n".join(donnees["ticket_id"]).encode("utf-8")).hexdigest(),
            "tickets": len(donnees),
            "groupes": donnees["group_id"].nunique(),
            "sources": donnees["source"].value_counts().sort_index().to_dict(),
        },
        "versions": {
            "python": platform.python_version(),
            **{nom: version(nom) for nom in VERSIONS_REQUISES},
        },
    }
    if dossier.exists():
        _verifier_export_existant(dossier, metadata)
        return dossier / NOM_MODELE_CATEGORIE

    tf_idf = {**TF_IDF, "ngram_range": tuple(TF_IDF["ngram_range"])}
    pipeline = Pipeline([
        ("texte", TfidfVectorizer(**tf_idf)),
        ("clf", LinearSVC(**SVM)),
    ])
    modele = CalibratedClassifierCV(
        estimator=pipeline, method="sigmoid", cv=partitions, ensemble=False, n_jobs=1,
    )
    with threadpool_limits(limits=1):
        modele.fit(donnees["texte"], donnees[CIBLE])
        ordre_classes = list(map(str, modele.classes_))
        if ordre_classes != metadata["classes"]:
            raise ValueError("L'ordre des classes du modèle diffère du contrat SmartIT.")

    # Publie l'artefact et ses métadonnées ensemble, sous une nouvelle version.
    DOSSIER_EXPERIMENTAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="export-", dir=DOSSIER_EXPERIMENTAL) as temporaire:
        etape = Path(temporaire)
        chemin = etape / NOM_MODELE_CATEGORIE
        joblib.dump(modele, chemin, compress=3)
        fichier_json = chemin.with_suffix(".json")
        fichier_json.write_text(
            json.dumps(
                {**metadata, "sha256_modele": sha256(chemin.read_bytes()).hexdigest()},
                ensure_ascii=False, indent=2,
            ) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        try:
            etape.rename(dossier)
        except OSError:
            if not dossier.is_dir():
                raise
            _verifier_export_existant(dossier, metadata)
    return dossier / NOM_MODELE_CATEGORIE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=VERSION_EXPERIMENTALE, help="Identifiant de l'export expérimental")
    args = parser.parse_args()
    try:
        modele = entrainer_et_exporter(args.version)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Modèle expérimental · {modele.relative_to(RACINE_PROJET)}")
    print(f"Métadonnées · {modele.with_suffix('.json').relative_to(RACINE_PROJET)}")


if __name__ == "__main__":
    main()
