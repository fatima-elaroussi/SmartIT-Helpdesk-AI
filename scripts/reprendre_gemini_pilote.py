"""Reprise bornée et traçable des neuf avis Gemini absents du pilote approuvé."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import httpx
from dotenv import dotenv_values

from scripts import validation_assistee_multi_llm as n9
from scripts.budget_gratuit import verifier_confirmation_gratuite


MAX_NOUVELLES_REQUETES = 27
MAX_TENTATIVES_PAR_TICKET = 3
RELANCES_503 = 2
RPM = 2
TPM = 6000


def verifier_cache(cache, initiales, lot, sha_corpus):
    """Vérifier les 60 entrées initiales et borner les nouvelles tentatives, même à la reprise."""
    index = {(r["ticket_id"], r["fournisseur"]): r for r in initiales}
    historiques = {}
    nouvelles = 0
    for fiche in lot:
        for fournisseur in n9.MODELES:
            identite = (fiche["ticket_id"], fournisseur)
            cle = n9.cle_cache("reel", fournisseur, fiche, sha_corpus)
            essais = cache.lire(cle)
            original = {k: v for k, v in index[identite].items() if k != "cache_reutilise"}
            if not essais or essais[0] != original:
                raise ValueError("L'avis initial ne correspond plus à l'instantané approuvé.")
            reserves = int(cache.incertain(cle))
            supplement = len(essais) - 1 + reserves
            if fournisseur == "groq" or original["statut"] == "ok":
                if supplement:
                    raise ValueError("Tentative supplémentaire inattendue sur un avis hors périmètre.")
            elif supplement > MAX_TENTATIVES_PAR_TICKET:
                raise ValueError("Plafond de reprise par ticket déjà dépassé.")
            nouvelles += supplement
            historiques[identite] = essais
    if nouvelles > MAX_NOUVELLES_REQUETES:
        raise ValueError("Plafond global de reprise déjà dépassé.")
    nombre_journal = cache.db.execute("SELECT count(*) FROM tentatives").fetchone()[0]
    nombre_reserves = cache.db.execute("SELECT count(*) FROM en_cours").fetchone()[0]
    if nombre_journal + nombre_reserves != len(initiales) + nouvelles:
        raise ValueError("Le cache contient des tentatives hors du périmètre du pilote.")
    return historiques, nouvelles


def fenetre_recente(historiques, lot):
    """Réutiliser les traces de la dernière minute en cas de redémarrage."""
    tickets = {f["ticket_id"]: f for f in lot}
    instant = time.monotonic()
    maintenant = datetime.now(timezone.utc)
    fenetre = []
    for (ticket, fournisseur), essais in historiques.items():
        if fournisseur != "gemini":
            continue
        tokens = n9.estimer_entree(tickets[ticket]["contenu"]) + n9.MAX_SORTIE
        for essai in essais:
            age = (maintenant - datetime.fromisoformat(essai["date_utc"])).total_seconds()
            if 0 <= age < 60:
                fenetre.append((instant - age, tokens))
    return sorted(fenetre)


def reprendre(cache, initiales, lot, sha_corpus, transport, *, plafond_lancement=MAX_NOUVELLES_REQUETES, rpm=RPM, tpm=TPM):
    """Seuls les neuf avis Gemini initiaux en erreur peuvent entrer dans ce transport."""
    historiques, nouvelles = verifier_cache(cache, initiales, lot, sha_corpus)
    cibles = {r["ticket_id"] for r in initiales if r["fournisseur"] == "gemini" and r["statut"] != "ok"}
    if len(cibles) != 9:
        raise ValueError("Le périmètre de reprise doit contenir exactement neuf tickets.")
    fenetre = fenetre_recente(historiques, lot)
    # Une erreur 429 rencontrée lors de cette reprise impose l'arrêt des appels.
    if any(e["http"] == 429 for (ticket, p), essais in historiques.items() if p == "gemini" for e in essais[1:]):
        return 0
    appels = 0
    for fiche in lot:
        ticket = fiche["ticket_id"]
        if ticket not in cibles:
            continue
        cle = n9.cle_cache("reel", "gemini", fiche, sha_corpus)
        essais = historiques[(ticket, "gemini")]
        while nouvelles < MAX_NOUVELLES_REQUETES and appels < plafond_lancement and len(essais) - 1 < MAX_TENTATIVES_PAR_TICKET:
            if essais[-1]["statut"] == "ok" or cache.incertain(cle):
                break
            reprise = essais[1:]
            if reprise:
                if reprise[-1]["http"] != 503 or not n9.attendre_relance_503(reprise, RELANCES_503):
                    break
            tokens = n9.estimer_entree(fiche["contenu"]) + n9.MAX_SORTIE
            if tokens > tpm:
                break
            fenetre = n9.attendre_quota(fenetre, tokens, rpm, tpm)
            if not cache.reserver(cle):
                break
            nouvelles += 1
            appels += 1
            debut = time.perf_counter()
            reponse = transport(fiche["contenu"])
            final = n9.resultat_tentative("gemini", fiche, "reel", reponse, time.perf_counter() - debut)
            cache.ajouter(cle, final)
            essais.append(final)
            print(f"Gemini : {ticket}, tentative de reprise {len(essais)-1}, état {final['statut']}, HTTP {final['http']}", flush=True)
            if reponse.http == 429:
                return appels
            if reponse.http != 503:
                break
    return appels


def produire_resultats(df, lot, initiales, cache, sha_corpus, appels, secondes, provenance):
    historiques, _ = verifier_cache(cache, initiales, lot, sha_corpus)
    resultats = []
    historique = []
    reprises = []
    for essais in historiques.values():
        historique.extend(essais)
        reprises.extend(essais[1:])
        resultats.append(dict(essais[-1], cache_reutilise=essais[0]["statut"] == "ok"))
    comparaison, mesures = n9.comparer_et_mesurer_dimensions(df, resultats, historique)
    mesures["execution"] = {
        "secondes_reprise_et_comparaison": round(secondes, 6),
        "nouveaux_appels": {"gemini": appels, "groq": 0},
        "appels_cumules_reprise": len(reprises),
        "avis_reutilises_du_cache": 51,
        "avis_gemini_recuperes": sum(r["fournisseur"] == "gemini" and r["statut"] == "ok" for r in resultats) - 21,
        "tentatives_historiques_initiales": 60,
        "cout_estime_connu_reprise_usd": round(sum(r["cout_estime_usd"] or 0 for r in reprises), 6),
        "tentatives_reprise_sans_usage": sum(r["tokens_entree"] is None or r["tokens_sortie_facturable"] is None for r in reprises),
    }
    out = n9.SORTIES/"pilote_reprise_gemini_reel"
    out.mkdir(parents=True, exist_ok=True)
    n9.exporter(out, df, lot, resultats, historique, comparaison, mesures, "reprise_gemini_reelle",
                {"gemini": appels, "groq": 0}, sha_corpus, provenance)
    n9.ecrire_json(out/"journal_reprise.json", reprises)
    # Support de lecture réellement aveugle : aucun label ni avis dans ce fichier.
    cibles = {r["ticket_id"] for r in comparaison if r["action_categorie"] in (n9.ARBITRAGE, n9.CONTROLE)}
    fiches = [{"ticket_id": f["ticket_id"], **f["contenu"]} for f in lot if f["ticket_id"] in cibles]
    n9.ecrire_csv(n9.pd.DataFrame(fiches, columns=["ticket_id", "texte_fr", "texte_anglais_original"]),
                   out/"relecture_categories_aveugle.csv")
    n9.ecrire_json(out/"relecture_categories_aveugle.json", fiches)
    n9.excel(out)
    return mesures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empreinte-lot-approuvee", required=True)
    parser.add_argument("--autoriser-appels-reels", action="store_true")
    args = parser.parse_args(argv)
    debut = time.perf_counter()
    _, df, lot = n9.preparer_experience(30)
    if n9.empreinte_lot(lot) != args.empreinte_lot_approuvee:
        parser.error("Empreinte scientifique différente du lot approuvé.")
    limites_gratuites=None
    if args.autoriser_appels_reels:
        opts=dotenv_values(n9.RACINE_PROJET/".env",interpolate=False)
        try:
            limites_gratuites=verifier_confirmation_gratuite(n9.SORTIES,opts,n9.MODELES)
        except ValueError as exc:
            parser.error(str(exc))
    archive = n9.SORTIES/"pilote_reevalue_reel"/"cache_pilote_initial.sqlite3"
    initiales, empreintes = n9.lire_pilote_reel(df, lot, chemin_cache=archive)
    sha_corpus = n9.sha_fichier(n9.CORPUS)
    chemin_cache = n9.SORTIES/"cache_reel.sqlite3"
    cache = n9.Cache(chemin_cache)
    try:
        verifier_cache(cache, initiales, lot, sha_corpus)
        appels = 0
        if args.autoriser_appels_reels:
            cle = opts.get("GEMINI_API_KEY") or opts.get("GOOGLE_API_KEY")
            if not cle:
                raise ValueError("Clé Gemini absente.")
            valeurs = [v for k,v in opts.items() if v and len(v) >= 8 and any(s in k.upper() for s in ("KEY","TOKEN","SECRET","PASSWORD"))]
            if any(r["signaux_residuels"] for r in n9.auditer_confidentialite(lot,df,valeurs)):
                raise ValueError("Signal sensible résiduel, aucun appel autorisé.")
            from scripts.campagne_multi_llm import etat_quotas
            _,plafonds,_,_=etat_quotas(cache,lot,sha_corpus,limites_gratuites=limites_gratuites)
            rpm=min(RPM,limites_gratuites["gemini"]["rpm"])
            tpm=min(TPM,limites_gratuites["gemini"]["tpm"])
            with httpx.Client(timeout=40, follow_redirects=False) as client:
                appels = reprendre(cache,initiales,lot,sha_corpus,
                                    lambda contenu: n9.transport_reel("gemini",contenu,cle,client),
                                    plafond_lancement=plafonds["gemini"],rpm=rpm,tpm=tpm)
        provenance = {"empreintes_initiales": empreintes, "fournisseur_autorise": "gemini",
                       "plafond_global_nouvelles_requetes": MAX_NOUVELLES_REQUETES,
                       "plafond_nouvelles_requetes_par_ticket": MAX_TENTATIVES_PAR_TICKET,
                       "relances_503": RELANCES_503,"rpm": RPM,"tpm": TPM}
        mesures = produire_resultats(df,lot,initiales,cache,sha_corpus,appels,time.perf_counter()-debut,provenance)
    finally:
        cache.fermer()
    print(n9.json_canonique(mesures["execution"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
