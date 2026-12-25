"""Tests hors ligne du verrou de budget nul."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import campagne_multi_llm as campagne
from scripts import validation_assistee_multi_llm as n9
from scripts.budget_gratuit import verifier_confirmation_gratuite


class TestBudgetGratuit(unittest.TestCase):
    def setUp(self):
        self.tmp=self.enterContext(TemporaryDirectory())
        self.dossier=Path(self.tmp)
        self.path=self.dossier/"complet_preparer/confirmation_offres_gratuites.json"
        self.path.parent.mkdir()
        self.opts={"GEMINI_API_KEY":"cle-fictive-gemini","GROQ_API_KEY":"cle-fictive-groq"}
        self.confirmation={"budget_max_dh":0}
        for fournisseur,cle in (("gemini",self.opts["GEMINI_API_KEY"]),("groq",self.opts["GROQ_API_KEY"])):
            self.confirmation[fournisseur]={
                "offre_gratuite_confirmee":True,"facturation_active":False,"credits_payants_utilises":False,
                "modele":n9.MODELES[fournisseur],"empreinte_cle":hashlib.sha256(cle.encode()).hexdigest(),
                "quotas_gratuits":{"rpm":2,"tpm":4000,"rpd":10,"tpd":20000},
            }

    def ecrire_confirmation(self):
        self.path.write_text(json.dumps(self.confirmation),encoding="utf-8")

    def test_absence_confirmation_bloque_avant_client(self):
        df=n9.pd.DataFrame([{"ticket_id":"fictif","source":"smartit_original","group_id":"g1",
                            "texte_fr":"Ticket fictif.","texte_source_en":"","categorie_candidate":"Matériel","priorite_candidate":"Moyenne"}])
        lot,_=campagne.preparer_corpus(df)
        empreinte=campagne.empreinte_campagne(lot,"sha")
        with (
            patch.object(n9,"charger_corpus",return_value=df),
            patch.object(n9,"sha_fichier",return_value="sha"),
            patch.object(n9,"SORTIES",self.dossier),
            patch.object(campagne,"dotenv_values",return_value=self.opts),
            patch.object(campagne.httpx,"Client") as client,
        ):
            with self.assertRaises(SystemExit):
                campagne.main(["--mode","reel","--autoriser-appels-reels","--empreinte-lot-approuvee",empreinte])
        client.assert_not_called()

    def test_refus_facturation_credits_ou_cle_changee(self):
        with self.assertRaises(ValueError):
            verifier_confirmation_gratuite(self.dossier,self.opts,n9.MODELES)
        self.ecrire_confirmation()
        limites=verifier_confirmation_gratuite(self.dossier,self.opts,n9.MODELES)
        self.assertEqual(limites["gemini"]["rpd"],10)
        with self.assertRaises(ValueError):
            verifier_confirmation_gratuite(self.dossier,{**self.opts,"GROQ_API_KEY":"autre-cle-fictive"},n9.MODELES)
        self.confirmation["gemini"]["facturation_active"]=True
        self.ecrire_confirmation()
        with self.assertRaises(ValueError):
            verifier_confirmation_gratuite(self.dossier,self.opts,n9.MODELES)
        self.confirmation["gemini"]["facturation_active"]=False
        self.confirmation["groq"]["credits_payants_utilises"]=True
        self.ecrire_confirmation()
        with self.assertRaises(ValueError):
            verifier_confirmation_gratuite(self.dossier,self.opts,n9.MODELES)

    def test_plafond_gratuit_quotidien(self):
        self.ecrire_confirmation()
        limites=verifier_confirmation_gratuite(self.dossier,self.opts,n9.MODELES)
        cache=n9.Cache(self.dossier/"cache.sqlite3")
        self.addCleanup(cache.fermer)
        lot=[{"ticket_id":"fictif","contenu":{"texte_fr":"Ticket fictif","texte_anglais_original":None},
              "empreinte_contenu":"hash","motif_blocage":None}]
        _,plafonds,_,_=campagne.etat_quotas(cache,lot,"sha",limites_gratuites=limites)
        self.assertLessEqual(plafonds["gemini"],10)
        self.assertLessEqual(plafonds["groq"],10)
        rep=n9.ReponseTransport(None,http=503,entree=100,sortie=50)
        for _ in range(10):
            r=n9.resultat_tentative("gemini",lot[0],"reel",rep,0.1)
            cache.ajouter(n9.cle_cache("reel","gemini",lot[0],"sha"),r)
        _,plafonds,_,_=campagne.etat_quotas(cache,lot,"sha",limites_gratuites=limites)
        self.assertEqual(plafonds["gemini"],0)


if __name__ == "__main__":
    unittest.main()
