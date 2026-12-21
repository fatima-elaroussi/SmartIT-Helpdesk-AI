"""Vérifie le RAG local et le contrat historique utilisé par Streamlit."""

import csv
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from modules import similarite
from modules.configuration import CATEGORIES


def fixture():
    return similarite.FicheConnaissance(
        kb_id="TEST-01",
        categorie="Impression",
        titre="Imprimante",
        description_probleme="Test imprimante",
        symptomes="File",
        mots_cles="imprimante",
        solution="Vérifier la file.",
        precautions="Signaler une file partagée au support.",
        source_url="https://support.microsoft.com/",
        source_organisation="Microsoft Support",
        date_consultation="2026-12-11",
        version="2.0.0",
        statut_validation="Proposition IA à relire",
    )


def ecrire_base(path, fiches):
    with path.open("w", encoding="utf-8", newline="") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=list(asdict(fixture())))
        writer.writeheader()
        writer.writerows(asdict(f) for f in fiches)


class TestBaseConnaissances(unittest.TestCase):
    def test_base_versionnee_et_provenance(self):
        fiches = similarite.charger_base_connaissances()
        self.assertEqual(set(f.categorie for f in fiches), set(CATEGORIES))
        self.assertEqual(len(set(f.kb_id for f in fiches)), len(fiches))
        self.assertEqual(
            {f.ligne_historique for f in fiches if f.ligne_historique is not None}, set(range(1, 19))
        )
        self.assertTrue(all(f.source_url.startswith("https://") for f in fiches))

    def test_schema_ou_donnees_invalides(self):
        with TemporaryDirectory() as dossier:
            fichier = Path(dossier) / "base.csv"
            fichier.write_text("kb_id,solution\nTEST-01,Texte\n", encoding="utf-8")
            self.assertEqual(
                similarite.rechercher_fiches("imprimante", chemin=fichier).etat,
                similarite.EtatRecherche.BASE_INDISPONIBLE,
            )
            for fiches in (
                [fixture(), fixture()],
                [replace(fixture(), categorie="Autre")],
                [replace(fixture(), source_url="http://support.microsoft.com/")],
                [replace(fixture(), date_consultation="pas une date")],
            ):
                with self.subTest(fiches=fiches):
                    ecrire_base(fichier, fiches)
                    with self.assertRaises(similarite.ErreurBaseConnaissances):
                        similarite.charger_base_connaissances(fichier)

    def test_base_vide_et_absente(self):
        with TemporaryDirectory() as dossier:
            fichier = Path(dossier) / "base.csv"
            self.assertEqual(similarite.rechercher_fiches("imprimante", chemin=fichier).etat,
                             similarite.EtatRecherche.BASE_INDISPONIBLE)
            ecrire_base(fichier, [])
            self.assertEqual(similarite.rechercher_fiches("imprimante", chemin=fichier).etat,
                             similarite.EtatRecherche.BASE_VIDE)

    def test_index_reutilise_puis_recharge(self):
        with TemporaryDirectory() as dossier:
            fichier = Path(dossier) / "base.csv"
            ecrire_base(fichier, [fixture()])
            with patch.object(similarite, "charger_base_connaissances",
                              wraps=similarite.charger_base_connaissances) as charger:
                similarite.rechercher_fiches("imprimante", chemin=fichier)
                similarite.rechercher_fiches("file", chemin=fichier)
                self.assertEqual(charger.call_count, 1)
                ecrire_base(fichier, [fixture(), replace(fixture(), kb_id="TEST-02")])
                self.assertEqual(len(similarite.rechercher_fiches("imprimante", chemin=fichier).fiches), 2)
                self.assertEqual(charger.call_count, 2)


class TestRecherche(unittest.TestCase):
    def setUp(self):
        impression = fixture()
        self.index = similarite.IndexConnaissances([
            impression,
            replace(impression, kb_id="TEST-02", categorie="Réseau et VPN",
                    titre="VPN", description_probleme="VPN 809", symptomes="Erreur", mots_cles="VPN"),
        ])

    def test_requete_vide_et_hors_vocabulaire(self):
        for requete in ("", " \t ", "!?"):
            self.assertEqual(self.index.rechercher(requete).etat, similarite.EtatRecherche.REQUETE_VIDE)
        self.assertEqual(self.index.rechercher("ornithologie").etat,
                         similarite.EtatRecherche.AUCUNE_FICHE_PERTINENTE)

    def test_scores_nuls_eligibilite_et_top_k(self):
        resultat = self.index.rechercher("vpn", top_k=3, seuil_min=0)
        self.assertEqual([item.fiche.kb_id for item in resultat.fiches], ["TEST-02"])
        score = resultat.fiches[0].score
        self.assertGreater(score, 0)
        self.assertTrue(self.index.rechercher("vpn", seuil_min=score).fiches)
        self.assertFalse(self.index.rechercher("vpn", seuil_min=1).fiches)
        self.assertTrue(resultat.fiches[0].en_dict()["source_url"].startswith("https://"))
        self.assertEqual(len(self.index.rechercher("imprimante vpn", top_k=1, seuil_min=0).fiches), 1)

    def test_filtrer_si_categorie_certaine(self):
        reduit = self.index.rechercher("imprimante vpn", categorie="Impression", seuil_min=0)
        self.assertEqual(reduit.filtre_categorie, "Impression")
        self.assertEqual([item.fiche.kb_id for item in reduit.fiches], ["TEST-01"])
        global_ = self.index.rechercher(
            "imprimante vpn", categorie="Impression", categorie_certaine=False, seuil_min=0
        )
        self.assertIsNone(global_.filtre_categorie)
        self.assertEqual({item.fiche.kb_id for item in global_.fiches}, {"TEST-01", "TEST-02"})

    def test_parametres_invalides(self):
        for top_k in (0, -1, True):
            with self.assertRaises(ValueError):
                self.index.rechercher("vpn", top_k=top_k)
        for seuil in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                self.index.rechercher("vpn", seuil_min=seuil)

    def test_passage_erreur_preserve_le_score_sans_code_commun(self):
        code = replace(fixture(), titre="Erreur 247", description_probleme="Le scanner signale erreur 247.")
        autre = replace(code, kb_id="TEST-11", titre="Erreur 2470", description_probleme="Le pilote graphique est endommagé.")
        index = similarite.IndexConnaissances((code, autre), representation="caracteres")
        ticket = "Le pilote graphique est endommagé. Le scanner signale erreur 247."
        avant = {p.fiche.kb_id: p for p in index.rechercher(ticket, seuil_min=0).fiches}
        apres = {p.fiche.kb_id: p for p in index.rechercher(ticket, seuil_min=0, contextualiser_codes=True).fiches}
        self.assertTrue(apres["TEST-01"].score_sur_passage_erreur)
        self.assertGreater(apres["TEST-01"].score, avant["TEST-01"].score)
        self.assertFalse(apres["TEST-11"].score_sur_passage_erreur)
        self.assertEqual(apres["TEST-11"].score, avant["TEST-11"].score)

    def test_contrat_historique(self):
        ancien = similarite.trouver_similaires("ornithologie", k=3)
        self.assertEqual(list(ancien.columns), ["probleme", "solution", "score"])
        self.assertEqual(len(ancien), 3)  # Comportement du prototype, conservé pour comparaison.
        self.assertTrue(ancien["score"].eq(0).all())
