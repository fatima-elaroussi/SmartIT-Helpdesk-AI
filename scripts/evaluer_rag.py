"""Comparer la recherche historique et les index V2 sur les jugements de développement."""

from dataclasses import dataclass
from statistics import mean

import pandas as pd

from modules.configuration import RACINE_PROJET
from modules.similarite import (
    BASE_HISTORIQUE, TOP_K_RAG, IndexConnaissances,
    charger_base_connaissances, trouver_similaires,
)


REQUETES_DEV = RACINE_PROJET / "data/evaluation/requetes_rag_dev.csv"
SEUILS_DEV = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


@dataclass(frozen=True)
class Exemple:
    requete_id: str
    requete: str
    pertinents: frozenset[str]


def charger_exemples() -> tuple[Exemple, ...]:
    dev = pd.read_csv(REQUETES_DEV, keep_default_na=False, dtype=str)
    if not dev["requete_id"].is_unique or dev["requete"].str.strip().eq("").any():
        raise ValueError("Requêtes vides ou identifiants dupliqués dans le fichier de développement.")
    return tuple(
        Exemple(l.requete_id, l.requete, frozenset(x for x in l.kb_ids_pertinents.split(";") if x))
        for l in dev.itertuples(index=False)
    )


def mesurer(exemples: tuple[Exemple, ...], predictions: list[list[str]], k: int = TOP_K_RAG) -> dict:
    if len(exemples) != len(predictions):
        raise ValueError("Chaque requête doit avoir une liste de résultats, même vide.")
    precisions, rappels, rangs = [], [], []
    absentes = faux_resultats = sans_resultat = 0
    for exemple, ids in zip(exemples, predictions):
        ids = ids[:k]
        sans_resultat += not ids
        if not exemple.pertinents:
            absentes += 1
            faux_resultats += bool(ids)
            continue
        trouves = set(ids) & exemple.pertinents
        precisions.append(len(trouves) / k)
        rappels.append(len(trouves) / len(exemple.pertinents))
        rangs.append(next((1 / i for i, kb_id in enumerate(ids, 1) if kb_id in trouves), 0.0))
    return {
        "requêtes avec réponse": len(precisions),
        "requêtes sans fiche pertinente": absentes,
        "Precision@K": mean(precisions) if precisions else None,
        "Recall@K": mean(rappels) if rappels else None,
        "MRR@K": mean(rangs) if rangs else None,
        "sans résultat": sans_resultat / len(exemples) if exemples else None,
        "faux résultats sans fiche": faux_resultats / absentes if absentes else None,
    }


def evaluer():
    fiches = charger_base_connaissances()
    exemples = charger_exemples()
    tous_ids = {f.kb_id for f in fiches}
    for exemple in exemples:
        if not exemple.pertinents <= tous_ids:
            raise ValueError(f"Jugement inconnu pour {exemple.requete_id}.")

    memes_fiches = [f for f in fiches if f.ligne_historique is not None]
    anciens_ids = {f.ligne_historique: f.kb_id for f in memes_fiches}
    if len(anciens_ids) != len(memes_fiches) or set(anciens_ids) != set(range(1, len(pd.read_csv(BASE_HISTORIQUE)) + 1)):
        raise ValueError("Il faut une correspondance un-à-un pour comparer les anciennes fiches.")
    ids_communs = set(anciens_ids.values())
    reference_commune = tuple(Exemple(e.requete_id, e.requete, e.pertinents & ids_communs) for e in exemples)
    historique = [
        [anciens_ids[i + 1] for i in trouver_similaires(e.requete).index] for e in reference_commune
    ]

    def predire(index, references, seuil):
        return [
            [v.fiche.kb_id for v in index.rechercher(e.requete, seuil_min=seuil).fiches]
            for e in references
        ]

    recherche = []
    for vue, base, references in [
        ("18 fiches communes", memes_fiches, reference_commune),
        ("Base V2 complète", fiches, exemples),
    ]:
        for representation in ("mots", "caracteres"):
            index = IndexConnaissances(base, representation)
            for seuil in SEUILS_DEV:
                recherche.append({
                    "périmètre": vue, "représentation": representation, "seuil": seuil,
                    **mesurer(references, predire(index, references, seuil)),
                })
    comparaison = pd.DataFrame(recherche)
    natifs = comparaison[comparaison["périmètre"].eq("Base V2 complète")]
    minimum = 0.80 * natifs["Recall@K"].max()
    candidat = natifs[natifs["Recall@K"].ge(minimum)].sort_values(
        ["faux résultats sans fiche", "Recall@K", "MRR@K", "seuil"],
        ascending=[True, False, False, False],
    ).iloc[0]
    face_a_face = pd.concat([
        pd.DataFrame([{"périmètre": "18 fiches communes", "représentation": "historique", **mesurer(reference_commune, historique)}]),
        comparaison[comparaison["seuil"].eq(candidat["seuil"])],
    ], ignore_index=True)
    return candidat, face_a_face, comparaison


def main() -> None:
    candidat, comparaison, grille = evaluer()
    print("Requêtes et jugements IA · développement seulement · K=3")
    print("Comparaison à périmètre commun puis sur la base complète")
    print(comparaison.round(3).to_string(index=False))
    print("\nGrille sur la base V2")
    print(grille[grille["périmètre"].eq("Base V2 complète")].round(3).to_string(index=False))
    print("\nProposition sur développement ·", candidat["représentation"], "seuil", candidat["seuil"])


if __name__ == "__main__":
    main()
