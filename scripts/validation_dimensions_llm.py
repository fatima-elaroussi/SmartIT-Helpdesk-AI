"""Décisions provisoires indépendantes par dimension pour le Notebook 9."""

from collections import Counter
import hashlib
import math
import re

from modules.configuration import CATEGORIES
from modules.priorite import A_VERIFIER, calculer_priorite


VERSION_METHODOLOGIE = "smartit-validation-par-dimension-v2"
TAUX_CONTROLE = 0.20
DIMENSIONS = ("categorie", "impact", "urgence", "priorite", "traduction", "groupement")

CONSENSUS_CATEGORIE = "Consensus automatique provisoire"
CONSENSUS_DIFFERENT = "Consensus différent de la catégorie candidate"
DESACCORD = "Désaccord entre les modèles"
AVIS_MANQUANT = "Avis manquant"
ABSTENTION = "Abstention ou ambiguïté"
ACCORD = "Accord provisoire"
INDETERMINE = "Indéterminé"
SANS_OBJET = "Sans objet"
CORRECTION = "Correction de traduction signalée"
GROUPE_NON_EVALUE = "Groupement à vérifier"
PRIORITE_CONFORME = "Calcul provisoire conforme"
PRIORITE_DIFFERENTE = "Calcul provisoire différent de la priorité candidate"
PRIORITE_DEPENDANTE = "À vérifier — axes à résoudre"

ARBITRAGE = "Arbitrage ciblé"
CONTROLE = "Contrôle échantillonné"
CLARIFICATION = "Clarification humaine"
ATTENTE = "Attente du second avis"
AUCUNE = "Aucune intervention immédiate"
RECALCUL = "Recalcul après résolution des axes"
CONTROLE_GROUPE = "Contrôle du groupement"
GROUPE_ASSOCIE = "Associé au contrôle du groupement"
ACTIONS_HUMAINES = {ARBITRAGE, CONTROLE, CLARIFICATION, CONTROLE_GROUPE}
STATUTS_CATEGORIE = (CONSENSUS_CATEGORIE, CONSENSUS_DIFFERENT, DESACCORD, AVIS_MANQUANT, ABSTENTION)


def avis(row, fournisseur, champ):
    return row.get(f"{fournisseur}_{champ}") if row.get(f"{fournisseur}_statut") == "ok" else None


def ambiguite_categorie(row, fournisseur):
    """Le contrat d'origine ne localisait pas toutes les ambiguïtés par champ."""
    texte = row.get(f"{fournisseur}_ambiguites") or ""
    return bool(re.search(
        r"(?i)\bcat[ée]gori(?:e|sation)\s+(?:m[ée]tier\s+)?(?:(?:est|reste|semble)\s+)?(?:ambigu\w*|incertain\w*|ind[ée]termin\w*|[àa] arbitrer)\b"
        r"|\b(?:ambigu[ïi]t[ée]|incertitude|h[ée]sitation)\s+(?:sur|quant [àa]|de)\s+(?:la\s+)?cat[ée]gorie\b",
        texte,
    ))


def evaluer_categorie(row):
    a, b = (avis(row, p, "categorie") for p in ("gemini", "groq"))
    valeurs = [v for v in (a, b) if v is not None]
    ambigu = any(ambiguite_categorie(row, p) for p in ("gemini", "groq") if avis(row, p, "categorie"))
    if a is None or b is None:
        conflit = ambigu or any(v not in CATEGORIES or v != row["categorie_candidate"] for v in valeurs)
        return AVIS_MANQUANT, ARBITRAGE if conflit else ATTENTE, None
    if a not in CATEGORIES or b not in CATEGORIES or ambigu:
        return ABSTENTION, ARBITRAGE, None
    if a != b:
        return DESACCORD, ARBITRAGE, None
    if a != row["categorie_candidate"]:
        return CONSENSUS_DIFFERENT, ARBITRAGE, a
    return CONSENSUS_CATEGORIE, AUCUNE, a


def evaluer_axe(row, champ, inconnu):
    a, b = (avis(row, p, champ) for p in ("gemini", "groq"))
    if a is None or b is None:
        return AVIS_MANQUANT, ATTENTE, inconnu if inconnu in (a, b) else None
    if inconnu in (a, b):
        return INDETERMINE, CLARIFICATION, inconnu
    if a != b:
        return DESACCORD, ARBITRAGE, None
    return ACCORD, AUCUNE, a


def evaluer_priorite(row):
    if AVIS_MANQUANT in (row["statut_impact"], row["statut_urgence"]):
        return AVIS_MANQUANT, RECALCUL, A_VERIFIER
    if row["statut_impact"] != ACCORD or row["statut_urgence"] != ACCORD:
        return PRIORITE_DEPENDANTE, RECALCUL, A_VERIFIER
    priorite = calculer_priorite(row["proposition_impact"], row["proposition_urgence"])
    statut = PRIORITE_CONFORME if priorite == row["priorite_candidate"] else PRIORITE_DIFFERENTE
    return statut, AUCUNE, priorite


def evaluer_traduction(row):
    if not row.get("traduction_applicable", row["source"] == "it_ticket_triage"):
        return SANS_OBJET, SANS_OBJET, SANS_OBJET
    a, b = (avis(row, p, "qualite_traduction") for p in ("gemini", "groq"))
    if a is None or b is None:
        action = ARBITRAGE if any(v in ("À arbitrer", "Correction mineure", "Correction majeure") for v in (a, b)) else ATTENTE
        return AVIS_MANQUANT, action, None
    if "À arbitrer" in (a, b):
        return ABSTENTION, ARBITRAGE, None
    if a != b:
        return DESACCORD, ARBITRAGE, None
    if a in ("Correction mineure", "Correction majeure"):
        return CORRECTION, ARBITRAGE, a
    return ACCORD, AUCUNE, a


def _ajouter_dimension(row, dimension, decision):
    statut, action, proposition = decision
    row[f"statut_{dimension}"] = statut
    row[f"action_{dimension}"] = action
    row[f"proposition_{dimension}"] = proposition


def _ordonner_audit(row, dimension, graine):
    return hashlib.sha256(f"{graine}|{dimension}|{row['ticket_id']}".encode("utf-8")).hexdigest()


def separer_dimensions(lignes_initiales, graine=42, taux=TAUX_CONTROLE):
    """Reprendre les avis existants sans modifier leurs valeurs ou leurs justifications."""
    lignes = []
    groupes = set()
    for initiale in lignes_initiales:
        row = dict(initiale)
        row["statut_methode_initiale"] = row.pop("statut_comparaison")
        row["intervention_methode_initiale"] = row.pop("intervention_humaine_ciblee")
        row["motif_methode_initiale"] = row.pop("motif_relecture")
        _ajouter_dimension(row, "categorie", evaluer_categorie(row))
        for champ, inconnu in (("impact", "Inconnu"), ("urgence", "Inconnue")):
            _ajouter_dimension(row, champ, evaluer_axe(row, champ, inconnu))
            row[f"{champ}_inconnu_observe"] = any(avis(row, p, champ) == inconnu for p in ("gemini", "groq"))
        _ajouter_dimension(row, "priorite", evaluer_priorite(row))
        _ajouter_dimension(row, "traduction", evaluer_traduction(row))
        action = CONTROLE_GROUPE if row["group_id"] not in groupes else GROUPE_ASSOCIE
        _ajouter_dimension(row, "groupement", (GROUPE_NON_EVALUE, action, None))
        groupes.add(row["group_id"])
        # Les champs de validation humaine demeurent sans décision.
        row["validation_humaine"] = "Non validé"
        lignes.append(row)

    for dimension, statut in (("categorie", CONSENSUS_CATEGORIE), ("impact", ACCORD), ("urgence", ACCORD), ("traduction", ACCORD)):
        consensus = [r for r in lignes if r[f"statut_{dimension}"] == statut]
        consensus.sort(key=lambda r: _ordonner_audit(r, dimension, graine))
        for row in consensus[:math.ceil(taux * len(consensus))]:
            row[f"action_{dimension}"] = CONTROLE
    for row in lignes:
        actions = [f"{d} : {row[f'action_{d}']}" for d in DIMENSIONS if row[f"action_{d}"] in ACTIONS_HUMAINES]
        row["intervention_humaine_ciblee"] = bool(actions)
        row["motif_relecture"] = " | ".join(actions)
    return lignes


def charge_par_dimension(lignes):
    dimensions = {}
    for d in DIMENSIONS:
        statuts = Counter(r[f"statut_{d}"] for r in lignes)
        actions = Counter(r[f"action_{d}"] for r in lignes)
        dimensions[d] = {
            "statuts": dict(statuts),
            "actions": dict(actions),
            "applicables": len(lignes) - statuts[SANS_OBJET],
            "arbitrages_cibles": actions[ARBITRAGE],
            "clarifications": actions[CLARIFICATION],
            "controles_echantillonnes": actions[CONTROLE],
            "controles_groupement": actions[CONTROLE_GROUPE],
            "charge_humaine_estimee": sum(actions[a] for a in ACTIONS_HUMAINES),
            "avis_manquants": statuts[AVIS_MANQUANT],
            "recalculs_automatiques_différés": actions[RECALCUL],
        }
        if d in ("impact", "urgence"):
            dimensions[d]["inconnus_observes"] = sum(r[f"{d}_inconnu_observe"] for r in lignes)
    dimensions["categorie"]["statuts"] = {s: dimensions["categorie"]["statuts"].get(s, 0) for s in STATUTS_CATEGORIE}
    dimensions["categorie"]["en_attente_gemini"] = sum(r["gemini_statut"] != "ok" and r["groq_statut"] == "ok" for r in lignes)
    dimensions["groupement"]["groupes_distincts"] = len({r["group_id"] for r in lignes})
    return dimensions
