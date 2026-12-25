"""Contrôles hors ligne de la reprise sélective et de son budget persistant."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import reprendre_gemini_pilote as reprise
from scripts import validation_assistee_multi_llm as n9


class TestRepriseGemini(unittest.TestCase):
    def setUp(self):
        dossier = self.enterContext(TemporaryDirectory())
        self.cache = n9.Cache(Path(dossier)/"cache.sqlite3")
        self.addCleanup(self.cache.fermer)
        self.lot = [
            {"ticket_id":f"fictif-{i}","contenu":{"texte_fr":f"Ticket fictif {i}","texte_anglais_original":None},
             "empreinte_contenu":f"hash-{i}", "motif_blocage":None}
            for i in range(30)
        ]
        self.initiales = []
        self.ok = n9.ReponseTransport(json.dumps({
            "categorie":"Matériel","impact":"Modéré","urgence":"Inconnue","qualite_traduction":"Sans objet",
            "justification":"Exemple fictif","ambiguites":[],"informations_manquantes":[],
        }),entree=100,sortie=20)
        for i, fiche in enumerate(self.lot):
            for p in n9.MODELES:
                rep = n9.ReponseTransport(None,http=503) if p=="gemini" and i<9 else self.ok
                r = n9.resultat_tentative(p,fiche,"reel",rep,0.01)
                self.cache.ajouter(n9.cle_cache("reel",p,fiche,"sha"),r)
                self.initiales.append({**r,"cache_reutilise":r["statut"]=="ok"})

    def test_plafond_global_et_par_ticket_persiste(self):
        transport = Mock(return_value=n9.ReponseTransport(None,http=503))
        with patch.object(n9,"attendre_quota",return_value=[]), patch.object(n9.time,"sleep"):
            self.assertEqual(reprise.reprendre(self.cache,self.initiales,self.lot,"sha",transport),27)
            self.assertEqual(reprise.reprendre(self.cache,self.initiales,self.lot,"sha",transport),0)
        self.assertEqual(transport.call_count,27)
        histoires,n = reprise.verifier_cache(self.cache,self.initiales,self.lot,"sha")
        self.assertEqual(n,27)
        for (ticket,p),h in histoires.items():
            cible = p=="gemini" and int(ticket.split("-")[-1])<9
            self.assertEqual(len(h),4 if cible else 1)

    def test_reprise_uniquement_neuf_tickets_et_avis_valides_conserves(self):
        transport = Mock(return_value=self.ok)
        with patch.object(n9,"attendre_quota",return_value=[]):
            self.assertEqual(reprise.reprendre(self.cache,self.initiales,self.lot,"sha",transport),9)
            self.assertEqual(reprise.reprendre(self.cache,self.initiales,self.lot,"sha",transport),0)
        self.assertEqual({a.args[0]["texte_fr"] for a in transport.call_args_list},
                         {f"Ticket fictif {i}" for i in range(9)})
        histoires,n = reprise.verifier_cache(self.cache,self.initiales,self.lot,"sha")
        self.assertEqual(n,9)
        self.assertTrue(all(h[-1]["statut"]=="ok" for h in histoires.values()))

    def test_429_suspend_les_reprises(self):
        transport = Mock(return_value=n9.ReponseTransport(None,http=429))
        with patch.object(n9,"attendre_quota",return_value=[]):
            self.assertEqual(reprise.reprendre(self.cache,self.initiales,self.lot,"sha",transport),1)
            self.assertEqual(reprise.reprendre(self.cache,self.initiales,self.lot,"sha",transport),0)
        transport.assert_called_once()


if __name__ == "__main__":
    unittest.main()
