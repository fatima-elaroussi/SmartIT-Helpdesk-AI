"""Tests locaux de la préparation, du cache et des quotas du corpus complet."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import campagne_multi_llm as campagne
from scripts import validation_assistee_multi_llm as n9


def ticket(i, fr, en=""):
    return {"ticket_id":f"fictif-{i}", "source":"smartit_original", "group_id":f"g-{i}",
            "texte_fr":fr, "texte_source_en":en, "categorie_candidate":"Matériel","priorite_candidate":"Moyenne"}


class TestPreparationCampagne(unittest.TestCase):
    def test_masquage_complementaire_et_compatibilite_du_cache(self):
        df = n9.pd.DataFrame([
            ticket(1,"Erreur VPN 809, échéance à 10 h."),
            ticket(2,"Alice rejoint le service demain. Bureau de Berlin.\nMerci d'avance !\nBob",
                   "Alice joins the department tomorrow. Berlin office.\nThank you in advance.\nBob"),
            ticket(3,"Contacter alice [at] example [dot] invalid."),
        ])
        ancien = n9.preparer_lot(df)
        lot, audit = campagne.preparer_corpus(df)
        self.assertEqual(lot[0]["contenu"],ancien[0]["contenu"])
        self.assertEqual(n9.cle_cache("reel","gemini",lot[0],"sha"),n9.cle_cache("reel","gemini",ancien[0],"sha"))
        self.assertIn("809",lot[0]["contenu"]["texte_fr"])
        self.assertNotEqual(n9.cle_cache("reel","gemini",lot[1],"sha"),n9.cle_cache("reel","gemini",ancien[1],"sha"))
        texte=json.dumps(lot[1]["contenu"]).lower()
        for valeur in ("alice","bob","berlin"):
            self.assertNotIn(valeur,texte)
        self.assertIsNone(lot[2]["contenu"])
        self.assertIn("coordonnée obfusquée",audit[2]["signaux_residuels"])

    def test_empreinte_et_refus_lancement_non_approuve(self):
        df=n9.pd.DataFrame([ticket(1,"Ticket fictif.")])
        lot,_=campagne.preparer_corpus(df)
        h=campagne.empreinte_campagne(lot,"sha")
        self.assertNotEqual(h,campagne.empreinte_campagne(lot,"autre"))
        with (
            patch.object(n9,"charger_corpus",return_value=df),
            patch.object(n9,"sha_fichier",return_value="sha"),
            patch.object(campagne,"dotenv_values",return_value={}),
            patch.object(campagne.httpx,"Client") as client,
        ):
            with self.assertRaises(SystemExit):
                campagne.main(["--mode","reel","--autoriser-appels-reels","--empreinte-lot-approuvee","invalide"])
            with self.assertRaises(SystemExit):
                n9.main(["--mode","reel","--taille","375"])
        client.assert_not_called()


class TestQuotasCampagne(unittest.TestCase):
    def setUp(self):
        self.tmp=self.enterContext(TemporaryDirectory())
        self.cache=n9.Cache(Path(self.tmp)/"cache.sqlite3")
        self.addCleanup(self.cache.fermer)
        self.lot=[{"ticket_id":f"fictif-{i}","contenu":{"texte_fr":f"Ticket fictif {i}","texte_anglais_original":None},
                   "empreinte_contenu":f"hash-{i}","motif_blocage":None} for i in range(3)]

    def test_pause_quota_persistante_et_fenetre(self):
        fiche=self.lot[0]
        r=n9.resultat_tentative("groq",fiche,"reel",n9.ReponseTransport(None,http=429,retry_after=3600),0.1)
        self.cache.ajouter(n9.cle_cache("reel","groq",fiche,"sha"),r)
        quotas,plafonds,fenetres,suspendus=campagne.etat_quotas(self.cache,self.lot,"sha")
        self.assertEqual(plafonds["groq"],0)
        self.assertIn("groq",suspendus)
        self.assertTrue(quotas["groq"]["pause_quota"])
        self.assertEqual(len(fenetres["groq"]),1)
        fake=Mock(return_value=n9.ReponseTransport(None,http=503))
        with patch.object(n9,"attendre_quota",return_value=[]):
            _,_,appels=n9.executer_lot(self.lot,self.cache,"sha",mode="reel",transport=fake,
                                        plafonds={"gemini":1,"groq":0},suspendus_initiaux=suspendus)
        self.assertEqual(appels,{"gemini":1})
        self.assertEqual(fake.call_args.args[0],"gemini")

    def test_plafond_quotidien_local_et_entetes(self):
        fiche=self.lot[0]
        rep=n9.ReponseTransport(None,http=503,entree=100,sortie=0,quotas={"x-ratelimit-remaining-requests":"2","x-ratelimit-reset-requests":"1h"})
        r=n9.resultat_tentative("groq",fiche,"reel",rep,0.1)
        for _ in range(85):
            self.cache.ajouter(n9.cle_cache("reel","groq",fiche,"sha"),r)
        q,plafonds,_,_=campagne.etat_quotas(self.cache,self.lot,"sha")
        self.assertEqual(q["groq"]["tentatives_24h_journal"],85)
        self.assertEqual(plafonds["groq"],2)

    def test_reprise_automatique_limitee_aux_503_et_quota(self):
        fiche=self.lot[0]
        erreur=n9.resultat_tentative("gemini",fiche,"reel",n9.ReponseTransport(None,http=None,erreur="ReadTimeout"),0.1)
        self.cache.ajouter(n9.cle_cache("reel","gemini",fiche,"sha"),erreur)
        fake=Mock(side_effect=AssertionError("Une erreur de délai incertaine ne doit pas être renvoyée."))
        _,_,appels=n9.executer_lot(self.lot[:1],self.cache,"sha",mode="reel",transport=fake,
                                    plafonds={"groq":0},relances_503=2,relances_uniquement_503=True)
        self.assertEqual(appels,{})
        fake.assert_not_called()


if __name__=="__main__":
    unittest.main()
