"""Audit hors ligne de l'échantillon synthétique du notebook 10."""
import ast
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from modules.classification import description_suffisante, nettoyer_texte
from modules.configuration import CATEGORIES, RACINE_PROJET
from modules.priorite import calculer_priorite, PRIORITES

ROOT = RACINE_PROJET
DATA = ROOT / "data"
SYN = DATA / "evaluation/test_synthetique_fr"
TICKETS = SYN / "SmartIT_108_synthetiques.csv"
HYPOTHESES = SYN / "SmartIT_hypotheses_IA.csv"
CANDIDATS = DATA / "processed/tickets_entrainement_v2_candidats.csv"
RAG = DATA / "evaluation/requetes_rag_dev.csv"
V1 = DATA / "tickets_entrainement.csv"
HISTORIQUE = DATA / "tickets_test_humain.csv"
BASES = [ROOT / p for p in ("tickets.db", "tickets_v1_avant_v2.db", "tickets_v2.db")]
COLONNES = (
    "id_test texte_fr lot_collecte redacteur annotateur_1 categorie_1 impact_1 urgence_1 priorite_1 "
    "justification_1 annotateur_2 categorie_2 impact_2 urgence_2 priorite_2 justification_2 "
    "arbitre categorie_finale impact_final urgence_finale priorite_finale justification_arbitrage statut"
).split()
CHAMPS_IA = "id_test categorie_proposee impact_propose urgence_proposee priorite_matrice origine".split()
SEUILS = {"signal": 0.50, "quasi": 0.80, "strict": 0.90}
# Rapprochements documentaires assistés, uniquement sur le texte et avant inférence.
# (numéro synthétique, identifiant de scénario ou famille, motif, exclusion)
FAMILLES = [
    (3, "H-002", "Appareil qui s'éteint au débranchement du chargeur", True),
    (12, "Printer/4", "Échec de la numérisation vers un dossier sur un multifonction", True),
    (12, "H-010", "Échec de la numérisation vers un dossier sur le copieur", True),
    (16, "Access/Accounts/3", "Demande de droit de modification, support différent", False),
    (17, "Software/4", "Page blanche à l'ouverture, paramètres du navigateur contre SAP", False),
    (19, "Email/0", "Défaut de synchronisation de la messagerie, clients différents", False),
    (19, "H-021", "Synchronisation de la boîte locale à rétablir", True),
    (21, "Access/Accounts/2", "Échec à la validation du second facteur, symptôme distinct", False),
    (24, "Access/Accounts/1", "Compte verrouillé, formation contre verrouillages répétés", False),
    (24, "H-054", "Compte verrouillé à débloquer, cause non précisée", True),
    (25, "S05-07", "Calendrier partagé, création contre impossibilité de partager", False),
    (27, "H-013", "Logiciel métier en panne collective, processus différents", False),
    (30, "S03-04", "MFA sur téléphone, ancien appareil contre code non reçu", False),
    (31, "S04-10", "Lecteur PDF bloqué, formulaires contre documents signés", False),
    (32, "Network/4", "Poste sans réseau, absence DHCP contre réseau non identifié", False),
    (36, "Printer/5", "Cartouches demandées, sans diagnostic de toner vide", False),
    (46, "Access/Accounts/4", "Droits du nouveau collègue, consultation contre compte ERP", False),
    (49, "Access/Accounts/0", "Mot de passe refusé après changement contre refus à la connexion", False),
    (50, "H-050", "Tunnel VPN interrompu toutes les deux minutes", True),
    (51, "Email/7", "Boîte de commandes sans réception, saturation explicite dans le cas synthétique", False),
    (54, "H-029", "Pavé tactile défaillant, intermittence contre blocage total", True),
    (56, "Email/5", "Archivage des anciens courriels, même action demandée", True),
    (57, "Access/Accounts/7", "Révocation des accès d'un prestataire, même intervention", True),
    (59, "DEV-14", "Certificat expiré, identité utilisateur contre certificat web", False),
    (62, "Network/7", "Terminaux de vente sans réseau, activité du magasin bloquée", True),
    (63, "Email/7", "Réception collective en panne, permanence contre boîte de facturation", False),
    (64, "Access/Accounts/3", "Droit de modification d'un dossier partagé, besoin d'écriture", True),
    (64, "H-051", "Droits d'écriture sur un dossier partagé", True),
    (69, "Email/4", "Calendrier mobile sans invitations, synchronisation des réunions", True),
    (70, "S05-02", "Envoi avec pièce jointe impossible, rejet contre attente en boîte d'envoi", False),
    (77, "Printer/2", "Ajout d'une imprimante à un poste, même demande", True),
    (77, "DEV-24", "Installation d'une imprimante sur un poste, type USB précisé en développement", True),
    (78, "Printer/6", "Imprimante à étiquettes en panne, expédition bloquée", True),
    (79, "Software/2", "Licence absente, simulateur contre environnement de développement", False),
    (85, "Printer/1", "File d'impression bloquée, suppression en cours contre absence de sortie", False),
    (86, "Email/1", "Envoi bloqué, brouillons contre boîte d'envoi", False),
    (88, "Network/6", "Portail Wi-Fi invité, boucle contre code absent", False),
    (93, "S04-01", "Fermeture du tableur, tri de colonne contre ouverture de tableau", False),
    (95, "Hardware/3", "Demande de webcam, sans mention d'un matériel endommagé", False),
    (97, "S06-09", "Impression très lente, durée anormale pour chaque document", True),
    (99, "S01-05", "Souris sans fil, défaut de charge contre absence de réponse malgré les piles", False),
    (101, "S01-07", "Grésillement audio, microphone intégré contre casque en réunion", False),
    (101, "H-020", "Micro intégré défaillant, grésillement contre absence de voix", False),
    (104, "Network/3", "Appels qui se figent, domicile contre salle de réunion", False),
    (107, "Hardware/0", "PC sans démarrage avec trois bips, même signature technique", True),
    (107, "H-017", "Bips au démarrage et écran noir", True),
]
# Cas à relire avec le guide. Ces remarques ne changent aucune hypothèse.
RESERVES = {
    13: "Accès aux ressources internes via tunnel actif : distinguer réseau et droits.",
    16: "Le contournement justifie l'impact faible, vérifier qu'il est suffisant.",
    21: "Connexion au portail : distinguer session applicative et authentification.",
    26: "Liste de diffusion : la demande porte sur la distribution des messages.",
    38: "Dommage matériel sans effet sur le travail précisé.",
    59: "Certificat utilisateur : vérifier la frontière entre identité et application.",
    64: "L'accès en écriture demandé prime sur le logiciel de devis.",
    83: "Transfert lent : cause réseau ou stockage non établie.",
    85: "La file est mentionnée sans nom d'imprimante. Le contexte des bons oriente le choix.",
    91: "Badge reconnu : la libération des impressions prime sur l'identification.",
    93: "Reprise du travail à chaque fermeture : ralentissement plausible, ampleur inconnue.",
    104: "Appels sur tous les appareils : connectivité probable, cause non confirmée.",
    105: "Alerte de consommable seule, sans blocage ni échéance explicite.",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normaliser(texte):
    return " ".join(unicodedata.normalize("NFKC", texte).casefold().split())


def lire_csv(path, colonnes):
    brut = path.read_bytes()
    if not brut.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"BOM UTF-8 absent dans {path.name}")
    lignes = list(csv.reader(StringIO(brut.decode("utf-8-sig"), newline=""), strict=True))
    if lignes[0] != colonnes or any(len(l) != len(colonnes) for l in lignes[1:]):
        raise ValueError(f"Schéma ou largeur de ligne incorrect dans {path.name}")
    table = pd.DataFrame(lignes[1:], columns=colonnes)
    if table.id_test.tolist() != [f"SYN-{i:03}" for i in range(1, 109)]:
        raise ValueError("Identifiants manquants, dupliqués, hors séquence ou désalignés.")
    return table


def charger():
    textes = lire_csv(TICKETS, COLONNES)
    hypotheses = lire_csv(HYPOTHESES, CHAMPS_IA)
    if (textes[COLONNES[4:-1]].ne("").any().any()
            or not textes.statut.eq("Synthétique — non validé").all()
            or not textes.redacteur.eq("IA générative").all()
            or not textes.lot_collecte.eq("synthetique_exploratoire_v1").all()
            or not hypotheses.origine.eq("IA — hypothèse de scénario").all()):
        raise ValueError("Provenance ou champs de décision incompatibles.")
    if hypotheses.categorie_proposee.value_counts().to_dict() != dict.fromkeys(CATEGORIES, 18):
        raise ValueError("Répartition des hypothèses non conforme.")
    if not (hypotheses.impact_propose.isin(["Faible", "Modéré", "Fort", "Inconnu"]).all()
            and hypotheses.urgence_proposee.isin(["Faible", "Moyenne", "Haute", "Inconnue"]).all()
            and hypotheses.priorite_matrice.isin([*PRIORITES, "À vérifier"]).all()):
        raise ValueError("Valeur hors nomenclature.")
    data = textes.merge(hypotheses, on="id_test", validate="one_to_one")
    data["priorite_recalculee"] = [calculer_priorite(i, u) for i, u in zip(data.impact_propose, data.urgence_proposee)]
    data["coherence_matrice"] = data.priorite_matrice.eq(data.priorite_recalculee)
    data["reserve_guide"] = [RESERVES.get(i, "") for i in range(1, 109)]
    data["texte_valide"] = [description_suffisante(t) and description_suffisante(nettoyer_texte(t))
                            and not re.search(r"[\x00-\x1f\x7f-\x9f\ufffd]", t) for t in data.texte_fr]
    return data


def references():
    """Construire les comparants en mémoire. Aucun texte SQLite n'est exporté."""
    refs = []
    fichiers = [CANDIDATS, V1, HISTORIQUE, RAG, *BASES]
    def ajouter(source, identifiant, texte, famille="", groupe=""):
        if isinstance(texte, str) and texte.strip():
            refs.append((source, str(identifiant), texte, famille, groupe))

    candidats = pd.read_csv(CANDIDATS, keep_default_na=False)
    if len(candidats) != 375 or candidats.ticket_id.nunique() != 375 or candidats.group_id.nunique() != 75:
        raise ValueError("Corpus candidat incomplet.")
    for r in candidats.itertuples():
        famille = r.scenario_id or r.famille_incident
        ajouter("V2 candidats", r.ticket_id, r.texte_fr, famille, r.group_id)
        if r.texte_source_en:
            ajouter("Triage sélection EN", r.ticket_id, r.texte_source_en, famille, r.group_id)
    for r in candidats.drop_duplicates("scenario_id").itertuples():
        ajouter("Scénarios V1", r.scenario_id, r.texte_scenario, r.scenario_id, r.group_id)
    for chemin, source in [(V1, "V1 entraînement"), (HISTORIQUE, "V1 test historique")]:
        for n, texte in enumerate(pd.read_csv(chemin, keep_default_na=False).texte, 1):
            ajouter(source, f"ligne-{n:03}", texte, f"H-{n:03}" if chemin == HISTORIQUE else "")
    for r in pd.read_csv(RAG, keep_default_na=False).itertuples():
        ajouter("RAG développement", r.requete_id, r.requete, r.requete_id)
    for db in BASES:
        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
            for identifiant, texte in conn.execute("SELECT id, texte FROM tickets ORDER BY id"):
                ajouter("Recette SQLite", f"{db.name}/{identifiant}", texte)

    # Extraction statique : aucun import ni appel des scripts de recette.
    recettes = sorted((ROOT / "tests").glob("test_*.py")) + sorted((ROOT / "scripts").glob("smoke_test_*.py"))
    for chemin in recettes:
        fichiers.append(chemin)
        code = ast.parse(chemin.read_text(encoding="utf-8-sig"))
        for node in ast.walk(code):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                    t.id.lower() in {"ticket", "texte", "description", "ticket_vpn_809_complet", "_message_tunnel"}
                    for t in node.targets) and isinstance(node.value, ast.Constant):
                ajouter("Recette code", f"{chemin.name}:{node.lineno}", node.value.value)
    for chemin in sorted((ROOT / "tests/fixtures").glob("vision*.json")):
        fichiers.append(chemin)
        fixture = json.loads(chemin.read_text(encoding="utf-8-sig"))
        for champ in ("texte_visible", "description_synthetique"):
            ajouter("Recette Vision", f"{chemin.name}/{champ}", fixture.get(champ))
    chemin = ROOT / "docs/moteur_classification_v2.md"
    fichiers.append(chemin)
    for n, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), 1):
        if ligne.startswith("| ") and " | 0,60 |" in ligne:
            ajouter("Démonstration", f"{chemin.name}:{n}", ligne.split("|")[1].strip(" «»"))

    # Contrôle de provenance complémentaire, distinct des données effectivement entraînées.
    for chemin in sorted((DATA / "raw/it_ticket_triage/data").glob("*.parquet")):
        fichiers.append(chemin)
        for ligne in pq.read_table(chemin, columns=["id", "body"]).to_pylist():
            ajouter("Triage brut EN", ligne["id"], ligne["body"])
    for chemin in sorted((DATA / "raw").glob("X_*.csv")):
        fichiers.append(chemin)
        for r in pd.read_csv(chemin, keep_default_na=False).itertuples():
            ajouter("Zenodo brut", f"{chemin.name}/{r.id}", r.text)
    table = pd.DataFrame(refs, columns=["source", "reference", "texte", "famille", "groupe"])
    return table, fichiers


def comparer_textes(data, refs):
    """Cosinus binaire du notebook 6. Le vocabulaire est éphémère et réservé à l'audit."""
    n = len(data)
    corpus = [*data.texte_fr, *refs.texte]
    cles = [normaliser(t) for t in corpus]
    cles_v1 = [normaliser(nettoyer_texte(t)) for t in corpus]
    matrice = normalize(CountVectorizer(analyzer="char", ngram_range=(3, 5), binary=True,
                                        lowercase=False, dtype=np.float64).fit_transform(cles))
    cosinus = (matrice[:n] @ matrice.T).toarray().clip(0, 1)
    suspects, voisins = [], []
    exclusions = {i: [] for i in range(n)}
    def lien(i, j, motif, exclure=False):
        if j < n:
            source, ref, famille, groupe = "Synthétique", data.id_test.iloc[j], "", ""
        else:
            ligne = refs.iloc[j - n]
            source, ref, famille, groupe = ligne.source, ligne.reference, ligne.famille, ligne.groupe
        return dict(id_test=data.id_test.iloc[i], source=source, reference=ref, famille=famille,
                    groupe=groupe, cosinus=round(float(cosinus[i, j]), 6), motif=motif, exclusion=exclure)

    for i in range(n):
        for source, sous_table in refs.groupby("source", sort=True):
            indices = sous_table.index.to_numpy() + n
            j = indices[np.argmax(cosinus[i, indices])]
            voisins.append(lien(i, j, "Voisin le plus proche de cette source"))
        for j in range(i + 1, len(cles)):
            score = cosinus[i, j]
            if cles[i] == cles[j]:
                motif = "Doublon exact" if corpus[i] == corpus[j] else "Égalité normalisée"
            elif cles_v1[i] and cles_v1[i] == cles_v1[j]:
                motif = "Égalité après nettoyage V1"
            elif score >= SEUILS["strict"]:
                motif = "Quasi-doublon strict"
            elif score >= SEUILS["quasi"]:
                motif = "Quasi-doublon"
            elif score >= SEUILS["signal"]:
                motif = "Similarité à examiner"
            else:
                continue
            exclure = motif != "Similarité à examiner"
            suspects.append(lien(i, j, motif, exclure))
            if exclure:
                exclusions[i].append(motif)
                if j < n:
                    exclusions[j].append(motif)
    for numero, famille, motif, exclure in FAMILLES:
        i = numero - 1
        candidats = np.flatnonzero(refs.famille.eq(famille).to_numpy()) + n
        if not len(candidats):
            raise ValueError(f"Famille de référence absente : {famille}")
        j = candidats[np.argmax(cosinus[i, candidats])]
        suspects.append(lien(i, j, "Famille possible · " + motif, exclure))
        if exclure:
            exclusions[i].append("Famille proche " + famille)
    for i, ligne in enumerate(data.itertuples()):
        if not ligne.texte_valide:
            exclusions[i].append("Texte non exploitable")
        if not ligne.coherence_matrice:
            exclusions[i].append("Priorité incohérente")
    data = data.copy()
    data["motif_exclusion"] = [" ; ".join(dict.fromkeys(exclusions[i])) for i in range(n)]
    data["admissible"] = data.motif_exclusion.eq("")
    return data, pd.DataFrame(suspects), pd.DataFrame(voisins)
