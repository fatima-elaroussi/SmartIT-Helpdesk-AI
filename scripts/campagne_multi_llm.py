"""Préparation et campagne progressive privée du corpus SmartIT V2 complet."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import re
import sqlite3
import time

import httpx
from dotenv import dotenv_values

from scripts import validation_assistee_multi_llm as n9
from scripts.budget_gratuit import verifier_confirmation_gratuite
from scripts.validation_dimensions_llm import CONSENSUS_CATEGORIE, CONSENSUS_DIFFERENT


VERSION_CONTROLE = "smartit-confidentialite-corpus-2026-12-23-v1"
VERSION_DATASET = "smartit-v2-annotations-multi-llm-v1"
TAILLE_LOT = 30
RPM = 2
TPM = 6000
RELANCES_503 = 2
PLAFOND_LOCAL_GROQ_24H = 90
PLAFOND_LOCAL_GROQ_TOKENS_24H = 180_000

# Signatures isolées et noms introduits par une action métier. Les noms
# repérés dans l'une des langues sont masqués dans les deux.
_NOM = r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'’-]{1,30}"
_FIN_SIGNATURE = re.compile(rf"^{_NOM}(?:[ \t]+{_NOM})?(?:[ \t]*\([^\n)]+\))?$")
_ENTREE = re.compile(rf"(?m)^[ \t]*({_NOM}(?:[ \t]+{_NOM})?)[ \t]+(?i:joins|starts|rejoint|intègre|commence|arrive|va rejoindre)\b")
_NOM_ACCES = re.compile(
    r"(?i)\b(?:same access as|same permissions as|mêmes droits que|mêmes accès que|line manager is|responsable hiérarchique est)"
    r"[ \t]+([a-zà-öø-ÿ'’-]{2,30})\b"
)
_CLOTURES = {"merci", "cordialement", "thanks", "regards", "cheers", "thx", "bonjour", "hello", "urgent", "help", "please"}
_SITE_FR = re.compile(rf"(?i:\b(?:bureau|magasin|site)\s+(?:d['’]|de\s+)|\bsalle(?:\s+de réunion)?\s+)({_NOM})\b")
_SITE_EN = re.compile(rf"\b({_NOM})[ \t]+(?i:office|shop)\b|(?i:\bmeeting room\s+)({_NOM})\b")
_GROUPE_INTERNE = re.compile(r"(?i)\b(?:[\w]+[-_][\w-]+(?=[ \t]+(?:group|groupe)\b)|(?<=groupe )[\w]+[-_][\w-]+\b|(?<=group )[\w]+[-_][\w-]+\b)")
_DOMAINE = re.compile(r"(?i)\b(?:[a-z0-9][a-z0-9-]*\.)+(?:local|internal|lan|corp|com|net|org|fr|ma|io|uk)\b")
_HOTE = re.compile(r"(?i)\b(?:pc|laptop|desktop|srv|host|ws|asset|emp)[-_][a-z0-9-]{3,}\b")
_IDENTIFIANT_ETENDU = re.compile(r"(?i)\b(?:asset tag|serial number|employee number|employee id|user id|username|matricule|numéro de série|identifiant utilisateur)[ \t]*(?:is\b|est\b|[:=])[ \t]*[^\s,;]+")
_PIED_OUTLOOK = re.compile(r"(?im)^[ \t]*(?:sent from outlook for android|envoyé d['’]outlook pour android)[ \t]*$")
_OBFUSQUE = re.compile(r"(?i)(?:\[at\]|\(at\)|\[arobase\]|\(arobase\))[ \t]+\w+")
_ADRESSE_POSTALE = re.compile(r"(?i)\b\d{1,5}[ ,]+(?:rue|avenue|boulevard|\w+[ \t]+(?:street|road|avenue))\b")
_OPAQUE = re.compile(r"\b(?=[A-Za-z0-9_-]{16,}\b)(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]+\b")

MASQUAGES_COMPLEMENTAIRES = (
    ("nom de groupe interne", _GROUPE_INTERNE, "[GROUPE INTERNE MASQUE]"),
    ("domaine", _DOMAINE, "[DOMAINE MASQUE]"),
    ("identifiant de poste", _HOTE, "[POSTE MASQUE]"),
    ("identifiant explicite", _IDENTIFIANT_ETENDU, "[IDENTIFIANT MASQUE]"),
    ("signature mobile", _PIED_OUTLOOK, ""),
)


def noms_complementaires(texte):
    if not texte:
        return set()
    noms = set(_ENTREE.findall(texte) + _NOM_ACCES.findall(texte))
    derniere = texte.strip().splitlines()[-1]
    if _FIN_SIGNATURE.fullmatch(derniere):
        noms.add(derniere.split(" (", 1)[0])
    return {n.casefold() for n in noms if n.casefold() not in _CLOTURES}


def lexique_noms(df):
    noms = set()
    for texte in list(df.texte_fr) + list(df.texte_source_en):
        noms.update(n.casefold() for n in n9.noms_detectes(texte))
        noms.update(noms_complementaires(texte))
    return sorted(noms - _CLOTURES, key=lambda nom: (-len(nom), nom))


def lexique_sites(df):
    """Déduire les noms de sites des contextes bilingues, sans les coder en dur."""
    sites = set()
    for texte in df.texte_fr:
        sites.update(n.casefold() for n in _SITE_FR.findall(texte))
    for texte in df.texte_source_en:
        sites.update(n.casefold() for paire in _SITE_EN.findall(texte) for n in paire if n)
    return sorted(sites, key=lambda valeur: (-len(valeur), valeur))


def motifs_residuels(texte, noms, valeurs_sensibles, sites=()):
    if not texte:
        return set()
    signaux = set(n9.signaux_sensibles(texte))
    if any(re.search(r"(?<!\w)" + re.escape(nom) + r"(?!\w)", texte, re.I) for nom in noms):
        signaux.add("nom reconnu")
    if any(re.search(r"(?<!\w)" + re.escape(site) + r"(?!\w)", texte, re.I) for site in sites):
        signaux.add("site ou salle identifiant")
    for motif, regex, _ in MASQUAGES_COMPLEMENTAIRES:
        if regex.search(texte):
            signaux.add(motif)
    if _OBFUSQUE.search(texte):
        signaux.add("coordonnée obfusquée")
    if _ADRESSE_POSTALE.search(texte):
        signaux.add("adresse postale possible")
    for m in _OPAQUE.finditer(re.sub(r"\[[^\]\n]+\]", "", texte)):
        # Les codes hexadécimaux techniques restent disponibles à l'annotation.
        if not re.fullmatch(r"0x[0-9a-f]+", m[0], re.I):
            signaux.add("identifiant alphanumérique ambigu")
    if any(valeur in texte for valeur in valeurs_sensibles):
        signaux.add("valeur sensible de configuration")
    return signaux


def preparer_corpus(df, valeurs_sensibles=()):
    """Renforcer le masquage à partir du filtre v3, sans modifier sa clé historique."""
    noms = lexique_noms(df)
    sites = lexique_sites(df)
    lot = n9.preparer_lot(df)
    controles = []
    sources = df.set_index("ticket_id")
    for fiche in lot:
        contenu = fiche["contenu"]
        traitements = set()
        residuels = set()
        source = sources.loc[fiche["ticket_id"]]
        if contenu is None:
            residuels.add("blocage du filtre historique")
        else:
            nouveau = {}
            for langue, texte in contenu.items():
                if texte is None:
                    nouveau[langue] = None
                    continue
                # L'ordre fixe des noms assure un masque cohérent entre langues.
                for i, nom in enumerate(noms, 1):
                    texte, n = re.subn(r"(?<!\w)" + re.escape(nom) + r"(?!\w)", f"[PERSONNE COMPLEMENTAIRE {i}]", texte, flags=re.I)
                    if n:
                        traitements.add("nom reconnu")
                for site in sites:
                    texte,n = re.subn(r"(?<!\w)" + re.escape(site) + r"(?!\w)", "[SITE INTERNE MASQUE]", texte, flags=re.I)
                    if n:
                        traitements.add("site ou salle identifiant")
                for motif, regex, masque in MASQUAGES_COMPLEMENTAIRES:
                    texte, n = regex.subn(masque, texte)
                    if n:
                        traitements.add(motif)
                texte = texte.strip()
                residuels.update(motifs_residuels(texte, noms, valeurs_sensibles, sites))
                if fiche["ticket_id"] in texte or (source["group_id"] and source["group_id"] in texte):
                    residuels.add("identifiant local")
                if not texte:
                    residuels.add("description vide après masquage")
                nouveau[langue] = texte
            if nouveau != contenu:
                fiche["masquage_ou_normalisation"] = True
            fiche["contenu"] = nouveau
        if residuels:
            fiche["contenu"] = None
            fiche["motif_blocage"] = "Contrôle confidentialité : " + ", ".join(sorted(residuels))
        fiche["empreinte_contenu"] = n9.empreinte(fiche["contenu"])
        controles.append({
            "ticket_id": fiche["ticket_id"], "source": source["source"], "group_id": source["group_id"],
            "masquage_historique_ou_complementaire": fiche["masquage_ou_normalisation"],
            "masquages_complementaires": sorted(traitements),
            "signaux_residuels": sorted(residuels), "admissible": not residuels,
        })
    return lot, controles


def empreinte_campagne(lot, sha_corpus):
    return n9.empreinte({"version_controle": VERSION_CONTROLE, "corpus_sha256": sha_corpus,
                        "lot_scientifique": n9.empreinte_lot(lot)})


def lire_cache(cache, lot, sha_corpus):
    """Associer chaque avis au contenu exact et à la configuration du fournisseur."""
    resultats = []
    historique = []
    for fiche in lot:
        for p in n9.MODELES:
            cle = n9.cle_cache("reel", p, fiche, sha_corpus)
            essais = cache.lire(cle)
            historique.extend(essais)
            if fiche["contenu"] is None:
                info = {"statut": "bloque_confidentialite", "erreur": fiche["motif_blocage"], "annotation": None}
            elif essais:
                info = dict(essais[-1], cache_reutilise=essais[-1]["statut"] == "ok")
            else:
                info = {"statut": "en_attente", "erreur": "Avis absent du cache", "annotation": None}
            raisons = []
            if cache.incertain(cle):
                raisons.append("Tentative interrompue à vérifier")
            if essais and sum(r["http"] == 503 for r in essais) > RELANCES_503 and essais[-1]["http"] == 503:
                raisons.append("Relances HTTP 503 épuisées")
            if essais and (essais[-1]["statut"] == "reponse_invalide" or
                           (essais[-1]["http"] is not None and essais[-1]["http"] not in (200,408,429,500,502,503,504))):
                raisons.append("Erreur définitive")
            if essais and essais[-1]["statut"]=="erreur_technique" and essais[-1]["http"] not in (503,429):
                raisons.append("Erreur technique à examiner avant nouvelle tentative")
            resultats.append({"ticket_id": fiche["ticket_id"], "fournisseur": p, "modele": n9.MODELES[p],
                              "mode": "reel", "empreinte_contenu": fiche["empreinte_contenu"], "cache_reutilise": False,
                              "motifs_reprise_differee": " | ".join(raisons), **info})
    return resultats, historique


def etat_quotas(cache, lot, sha_corpus, *, maintenant=None, limites_gratuites=None):
    """Calcul conservateur depuis le journal, sans requête de disponibilité."""
    maintenant = maintenant or datetime.now(timezone.utc)
    instant = time.monotonic()
    fenetres = {p: [] for p in n9.MODELES}
    tous = {p: [] for p in n9.MODELES}
    tokens = {n9.cle_cache("reel", p, f, sha_corpus): n9.estimer_entree(f["contenu"]) + n9.MAX_SORTIE
              for f in lot if f["contenu"] is not None for p in n9.MODELES}
    for cle, valeur in cache.db.execute("SELECT cle,resultat FROM tentatives ORDER BY id"):
        r = json.loads(valeur)
        p = r["fournisseur"]
        if r["mode"] != "reel" or p not in tous:
            continue
        date = datetime.fromisoformat(r["date_utc"])
        age = max(0, (maintenant - date).total_seconds())
        reservation = tokens.get(cle, TPM)
        usage = r["tokens_entree"] + r["tokens_sortie_facturable"] if r["tokens_entree"] is not None and r["tokens_sortie_facturable"] is not None else reservation
        tous[p].append((r, age, usage))
        if age < 60:
            # Réserver le maximum prudent si un ancien contenu n'est plus dans le lot.
            fenetres[p].append((instant - age, tokens.get(cle, TPM)))
    plafonds = {}
    suspendus = set()
    informations = {}
    for p, valeurs in tous.items():
        recentes = sum(age < 86400 for _, age, _ in valeurs)
        tokens_recents = sum(usage for _, age, usage in valeurs if age < 86400)
        plafond = min(TAILLE_LOT, max(0, PLAFOND_LOCAL_GROQ_24H - recentes)) if p == "groq" else TAILLE_LOT
        if p == "groq":
            reserve_max = max(tokens.values(), default=TPM)
            plafond = min(plafond, max(0, (PLAFOND_LOCAL_GROQ_TOKENS_24H - tokens_recents)//reserve_max))
        if limites_gratuites:
            gratuites = limites_gratuites[p]
            plafond = min(plafond, max(0, gratuites["rpd"] - recentes))
            if gratuites["tpd"] is not None:
                reserve_max = max(tokens.values(), default=TPM)
                plafond = min(plafond, max(0, (gratuites["tpd"] - tokens_recents)//reserve_max))
        dernier = valeurs[-1] if valeurs else (None, None, None)
        if dernier[0] and dernier[0]["http"] == 429:
            # Sans délai fournisseur, attendre une fenêtre de quota conservative.
            if dernier[1] < (dernier[0].get("retry_after") or 86400):
                plafond = 0
                suspendus.add(p)
        quotas = next((r for r, _, _ in reversed(valeurs) if r.get("quotas_observes")), None)
        if quotas:
            entetes = quotas["quotas_observes"]
            reste = entetes.get("x-ratelimit-remaining-requests", "")
            reset = entetes.get("x-ratelimit-reset-requests", "")
            parties = re.findall(r"(\d+(?:\.\d+)?)([dhms])", reset)
            delai = sum(float(n)*{"d":86400,"h":3600,"m":60,"s":1}[u] for n,u in parties) if parties else 86400
            age = (maintenant - datetime.fromisoformat(quotas["date_utc"])).total_seconds()
            if reste.isdigit() and age < delai:
                plafond = min(plafond, int(reste))
                if plafond == 0:
                    suspendus.add(p)
        plafonds[p] = plafond
        informations[p] = {"tentatives_24h_journal": recentes, "tokens_24h_connus_ou_reserves": tokens_recents, "plafond_lot_local": plafond,
                            "pause_quota": p in suspendus,
                            "quotas_gratuits_confirmes": limites_gratuites[p] if limites_gratuites else None,
                            "derniers_entetes_connus": quotas["quotas_observes"] if quotas else {},
                            "date_entetes": quotas["date_utc"] if quotas else None}
    return informations, plafonds, fenetres, suspendus


def budget_restant(lot, resultats, historique, quotas):
    index = {(r["ticket_id"], r["fournisseur"]): r for r in resultats}
    budget = {}
    for p in n9.MODELES:
        eligibles = [f for f in lot if f["contenu"] is not None and index[(f["ticket_id"], p)]["statut"] != "ok"]
        planifiables = [f for f in eligibles if not index[(f["ticket_id"], p)].get("motifs_reprise_differee")]
        valides = [r for r in historique if r["fournisseur"] == p and r["statut"] == "ok" and r["cout_estime_usd"] is not None]
        moyenne = sum(r["cout_estime_usd"] for r in valides)/len(valides) if valides else None
        entree = sum(n9.estimer_entree(f["contenu"]) for f in eligibles)
        budget[p] = {"avis_valides_cache": sum(r["fournisseur"] == p and r["statut"] == "ok" for r in resultats),
                     "avis_a_completer": len(eligibles), "avis_planifiables": len(planifiables),
                     "budget_max_dh": 0, "estimations_tarif_payant_hypothetiques": True,
                     "avis_différés": len(eligibles)-len(planifiables), "cout_moyen_observe_usd": moyenne,
                     "cout_restant_hypothese_usages_observes_usd": round(moyenne*len(eligibles),6) if moyenne is not None else None,
                     "tokens_entree_estimes": entree,
                     "cout_restant_scenario_500_tokens_usd": round(n9.cout_tokens(p,entree,len(eligibles)*500),6),
                     "cout_restant_scenario_1536_tokens_usd": round(n9.cout_tokens(p,entree,len(eligibles)*n9.MAX_SORTIE),6),
                     "quotas": quotas[p]}
    return budget


def exporter_campagne(out, df, lot, resultats, historique, appels, controles, sha_corpus, empreinte, *, mode, avis_reutilises):
    """Créer uniquement des propositions provisoires, avec provenance et couverture."""
    comparaison, mesures = n9.comparer_et_mesurer_dimensions(df, resultats, historique)
    mesures["execution"] = {"nouveaux_appels": appels, "avis_reutilises_du_cache": avis_reutilises}
    par_id = {r["ticket_id"]: r for r in lot}
    lignes = []
    for row in comparaison:
        fiche = par_id[row["ticket_id"]]
        ligne = {k:row[k] for k in ("ticket_id","source","group_id","categorie_candidate")}
        ligne.update({"version_dataset": VERSION_DATASET, "empreinte_campagne": empreinte,
                      "statut_confidentialite": "Admissible" if fiche["contenu"] else "Isolé",
                      "texte_fr": (fiche["contenu"] or {}).get("texte_fr"),
                      "texte_anglais_original": (fiche["contenu"] or {}).get("texte_anglais_original")})
        for d in ("categorie","impact","urgence","priorite","traduction","groupement"):
            ligne[f"{d}_provisoire"] = row[f"proposition_{d}"]
            ligne[f"statut_{d}"] = row[f"statut_{d}"]
            ligne[f"action_{d}"] = row[f"action_{d}"]
        ligne["validation_humaine"] = "Non validé"
        lignes.append(ligne)
    consensus = [r for r in comparaison if r["statut_categorie"] in (CONSENSUS_CATEGORIE, CONSENSUS_DIFFERENT)]
    a_arbitrer = [r for r in comparaison if r["statut_categorie"] != CONSENSUS_CATEGORIE]
    mesures["couverture_corpus"] = {
        "tickets": len(lot), "admissibles": sum(c["admissible"] for c in controles),
        "isoles_confidentialite": sum(not c["admissible"] for c in controles),
        "avis_valides": sum(r["statut"] == "ok" for r in resultats), "emplacements_avis": len(resultats),
        "paires_valides": mesures["paires_valides"], "consensus_categorie": len(consensus),
        "couverture_categorie_consensus": len(consensus)/len(lot),
        "distribution_categories_provisoires": dict(Counter(r["categorie_provisoire"] or "Non résolue" for r in lignes)),
    }
    n9.exporter(out,df,lot,resultats,historique,comparaison,mesures,mode,appels,sha_corpus,
                {"version_controle": VERSION_CONTROLE,"empreinte_campagne": empreinte,"version_dataset": VERSION_DATASET})
    n9.ecrire_csv(n9.pd.DataFrame(lignes),out/"dataset_annote_automatiquement_v1.csv")
    n9.ecrire_csv(n9.pd.DataFrame(consensus,columns=list(comparaison[0])),out/"tickets_en_consensus.csv")
    n9.ecrire_csv(n9.pd.DataFrame(a_arbitrer,columns=list(comparaison[0])),out/"tickets_a_arbitrer_ou_completer.csv")
    n9.ecrire_json(out/"version_dataset.json",{"version":VERSION_DATASET,"empreinte_campagne":empreinte,
                    "sha256_dataset":n9.sha_fichier(out/"dataset_annote_automatiquement_v1.csv"),
                    "couverture":mesures["couverture_corpus"], "validation_humaine":False})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    couverture = mesures["couverture_corpus"]
    labels = ["Tickets admissibles", "Paires d'avis valides", "Catégories en consensus"]
    nombres = [couverture["admissibles"], couverture["paires_valides"], couverture["consensus_categorie"]]
    fig, ax = plt.subplots(figsize=(8.5,3.5))
    ax.barh(labels,nombres,color=["#287C79","#205EBE","#D0803D"])
    ax.bar_label(ax.containers[0],padding=4)
    ax.set_xlim(0,len(lot)*1.12)
    ax.invert_yaxis()
    ax.set_xlabel(f"Tickets sur {len(lot)}")
    ax.set_title("Couverture réelle des avis — annotations provisoires")
    fig.tight_layout()
    fig.savefig(out/"couverture_corpus.png",dpi=160)
    plt.close(fig)
    return mesures


def ecrire_preparation(out, lot, controles, empreinte, sha_corpus, budget, quotas):
    out.mkdir(parents=True, exist_ok=True)
    n9.ecrire_json(out/"contenus_anonymises_a_relire.json",lot)
    n9.ecrire_json(out/"audit_confidentialite.json",{"version_controle":VERSION_CONTROLE,"empreinte_campagne":empreinte,
                    "corpus_sha256":sha_corpus,"tickets":len(lot),"admissibles":sum(c["admissible"] for c in controles),
                    "isoles":sum(not c["admissible"] for c in controles),"resultats":controles})
    lignes = [{"ticket_id":f["ticket_id"],"admissible":f["contenu"] is not None,
               "texte_fr":(f["contenu"] or {}).get("texte_fr"),"texte_anglais_original":(f["contenu"] or {}).get("texte_anglais_original")}
              for f in lot]
    n9.ecrire_csv(n9.pd.DataFrame(lignes),out/"lot_anonymise_a_relire.csv")
    isoles = [{"ticket_id":r["ticket_id"],"source":r["source"],"group_id":r["group_id"],
               "motif":" | ".join(r["signaux_residuels"])} for r in controles if not r["admissible"]]
    n9.ecrire_csv(n9.pd.DataFrame(isoles,columns=["ticket_id","source","group_id","motif"]),out/"tickets_isoles_confidentialite.csv")
    n9.ecrire_json(out/"budget_restant.json",budget)
    n9.ecrire_json(out/"quotas_observes.json",quotas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preparer","reel"), default="preparer")
    parser.add_argument("--autoriser-appels-reels", action="store_true")
    parser.add_argument("--empreinte-lot-approuvee", default="")
    parser.add_argument("--sans-excel", action="store_true")
    args=parser.parse_args(argv)
    df=n9.charger_corpus()
    sha_corpus=n9.sha_fichier(n9.CORPUS)
    opts=dotenv_values(n9.RACINE_PROJET/".env",interpolate=False)
    valeurs=[v for k,v in opts.items() if v and len(v)>=8 and any(s in k.upper() for s in ("KEY","TOKEN","SECRET","PASSWORD"))]
    lot, controles=preparer_corpus(df,valeurs)
    empreinte=empreinte_campagne(lot,sha_corpus)
    if args.mode=="reel" and (not args.autoriser_appels_reels or args.empreinte_lot_approuvee!=empreinte):
        parser.error("L'empreinte exacte du lot complet et l'autorisation d'appels réels sont obligatoires.")
    if args.mode=="preparer" and args.autoriser_appels_reels:
        parser.error("Le mode préparation est exclusivement hors ligne.")
    limites_gratuites = None
    if args.mode=="reel":
        try:
            limites_gratuites = verifier_confirmation_gratuite(n9.SORTIES, opts, n9.MODELES)
        except ValueError as exc:
            parser.error(str(exc))
    chemin=n9.SORTIES/"cache_reel.sqlite3"
    # Le mode de préparation ne peut modifier le cache historique.
    out=n9.SORTIES/("complet_preparer" if args.mode=="preparer" else "complet_validation_reel")
    out.mkdir(parents=True,exist_ok=True)
    verrou=None
    if args.mode=="reel":
        verrou=sqlite3.connect(out/"verrou_campagne.sqlite3",timeout=0)
        try:
            verrou.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            verrou.close()
            parser.error("Une autre tranche de campagne est en cours.")
    cache=n9.Cache(chemin,lecture_seule=args.mode=="preparer")
    try:
        resultats,historique=lire_cache(cache,lot,sha_corpus)
        valides_avant = {(r["ticket_id"],r["fournisseur"]) for r in resultats if r["statut"]=="ok"}
        avis_reutilises = len(valides_avant)
        quotas,plafonds,fenetres,suspendus=etat_quotas(cache,lot,sha_corpus,limites_gratuites=limites_gratuites)
        budget=budget_restant(lot,resultats,historique,quotas)
        ecrire_preparation(out,lot,controles,empreinte,sha_corpus,budget,quotas)
        appels={p:0 for p in n9.MODELES}
        if args.mode=="reel":
            n9.ecrire_json(out/"budget_avant_tranche.json",budget)
            cles={"gemini":opts.get("GEMINI_API_KEY") or opts.get("GOOGLE_API_KEY"),"groq":opts.get("GROQ_API_KEY")}
            if not all(cles.values()):
                raise ValueError("Clés fournisseurs incomplètes.")
            rpm = min(RPM, *(q["rpm"] for q in limites_gratuites.values()))
            tpm = min(TPM, *(q["tpm"] for q in limites_gratuites.values()))
            with httpx.Client(timeout=40,follow_redirects=False) as client:
                resultats,historique,appels=n9.executer_lot(lot,cache,sha_corpus,mode="reel",
                    transport=lambda p,c:n9.transport_reel(p,c,cles[p],client),max_appels=TAILLE_LOT,rpm=rpm,tpm=tpm,
                    relances_503=RELANCES_503,plafonds=plafonds,fenetres_initiales=fenetres,suspendus_initiaux=suspendus,
                    relances_uniquement_503=True)
            # Les décisions sont recalculées à partir du journal persistant.
            resultats,historique=lire_cache(cache,lot,sha_corpus)
            for r in resultats:
                r["cache_reutilise"] = (r["ticket_id"],r["fournisseur"]) in valides_avant
            appels={p:appels.get(p,0) for p in n9.MODELES}
            quotas,_,_,_=etat_quotas(cache,lot,sha_corpus,limites_gratuites=limites_gratuites)
            budget=budget_restant(lot,resultats,historique,quotas)
            n9.ecrire_json(out/"budget_restant.json",budget)
            n9.ecrire_json(out/"quotas_observes.json",quotas)
        mesures=exporter_campagne(out,df,lot,resultats,historique,appels,controles,sha_corpus,empreinte,
                    mode="reel" if args.mode=="reel" else "preparation_cache_reel",avis_reutilises=avis_reutilises)
        if not args.sans_excel:
            n9.excel(out)
        print("Empreinte campagne :",empreinte)
        print("Couverture :",n9.json_canonique(mesures["couverture_corpus"]))
        print("Budget restant avant tranche :",n9.json_canonique(budget))
        print("Nouveaux appels :",n9.json_canonique(appels))
    finally:
        cache.fermer()
        if verrou is not None:
            verrou.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
