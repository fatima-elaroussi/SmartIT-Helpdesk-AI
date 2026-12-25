"""Exécuter les tranches gratuites successives jusqu'aux limites disponibles."""

import argparse
import json
from datetime import datetime, timezone

from dotenv import dotenv_values

from scripts import campagne_multi_llm as campagne
from scripts import validation_assistee_multi_llm as n9
from scripts.budget_gratuit import verifier_confirmation_gratuite


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empreinte-lot-approuvee",required=True)
    parser.add_argument("--autoriser-appels-reels",action="store_true")
    args=parser.parse_args(argv)
    if not args.autoriser_appels_reels:
        parser.error("Autorisation explicite de la campagne réelle requise.")
    opts=dotenv_values(n9.RACINE_PROJET/".env",interpolate=False)
    try:
        verifier_confirmation_gratuite(n9.SORTIES,opts,n9.MODELES)
    except ValueError as exc:
        parser.error(str(exc))
    out=n9.SORTIES/"complet_validation_reel"
    chemin=out/"suivi_tranches.json"
    suivi=json.loads(chemin.read_text(encoding="utf-8")) if chemin.is_file() else []
    while True:
        campagne.main(["--mode","reel","--autoriser-appels-reels",
                       "--empreinte-lot-approuvee",args.empreinte_lot_approuvee,"--sans-excel"])
        mesures=json.loads((out/"metriques.json").read_text(encoding="utf-8"))
        appels=mesures["execution"]["nouveaux_appels"]
        if any(n>campagne.TAILLE_LOT for n in appels.values()):
            raise RuntimeError("Plafond d'une tranche dépassé.")
        quotas=json.loads((out/"quotas_observes.json").read_text(encoding="utf-8"))
        suivi.append({"date_utc":datetime.now(timezone.utc).isoformat(),"appels":appels,
                      "couverture":mesures["couverture_corpus"],"quotas":quotas,
                      "statuts_categorie":mesures["statuts"]})
        n9.ecrire_json(chemin,suivi)
        print("Tranche terminée :",n9.json_canonique(suivi[-1]),flush=True)
        budget=json.loads((out/"budget_restant.json").read_text(encoding="utf-8"))
        if not any(appels.values()) or all(
            not budget[p]["avis_planifiables"] or not quotas[p]["plafond_lot_local"] for p in n9.MODELES
        ):
            break
    n9.excel(out)
    print("Tranches suspendues ou épuisées ; cache et classeur conservés.",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
