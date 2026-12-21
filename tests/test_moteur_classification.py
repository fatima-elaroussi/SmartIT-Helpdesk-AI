"""Tests des artefacts locaux et du routage avec un Gemini simulé."""

from errno import EACCES
from hashlib import sha256
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from modules import classification
from modules.configuration import (
    CATEGORIES,
    MODELE_CATEGORIE_EXPERIMENTAL,
    MODELE_CATEGORIE_HISTORIQUE,
    MODELE_PRIORITE_HISTORIQUE,
    SEUIL_COMPARAISON,
    SEUIL_EXPERIMENTAL,
    ConfigurationClassification,
    ModeClassification,
)
from modules.priorite import A_VERIFIER, PRIORITES, calculer_priorite
from modules.routage import (
    DecisionRoutage,
    MoteurClassification,
    StatutValidation,
    decider_routage,
    valider_par_technicien,
)
from scripts.entrainer_modele_experimental import CORPUS


TEXTE = "Bonjour, tous mes documents restent bloqués dans la file d'impression."


class TestArtefactsLocaux(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configuration = ConfigurationClassification(mode=ModeClassification.EXPERIMENTAL)
        cls.modele = classification.charger_modele_categorie(cls.configuration)
        cls.metadata = json.loads(MODELE_CATEGORIE_EXPERIMENTAL.with_suffix(".json").read_text(encoding="utf-8"))

    def test_recette_exportee(self):
        estimateur = self.modele.classifieur
        self.assertIsInstance(estimateur, CalibratedClassifierCV)
        self.assertEqual(estimateur.method, "sigmoid")
        self.assertIs(estimateur.ensemble, False)
        params = estimateur.estimator.get_params()
        self.assertEqual(params["texte__analyzer"], "char_wb")
        self.assertEqual(params["texte__ngram_range"], (3, 5))
        self.assertIs(params["texte__sublinear_tf"], True)
        self.assertEqual(params["clf__C"], 0.5)
        self.assertIsNone(params["clf__class_weight"])
        self.assertEqual(self.metadata["donnees"]["sha256"], sha256(CORPUS.read_bytes()).hexdigest())
        self.assertEqual(self.modele.version_modele, self.metadata["version_modele"])
        self.assertEqual(self.modele.calibration, "sigmoid")

    def test_calibration_par_groupes(self):
        corpus = pd.read_csv(CORPUS, usecols=["group_id", "categorie_candidate"])
        cv = self.modele.classifieur.cv
        self.assertEqual(len(cv), 3)
        self.assertEqual(len(corpus), 375)
        self.assertEqual(corpus["group_id"].nunique(), 75)
        for i, j in cv:
            self.assertTrue(set(corpus.iloc[i]["group_id"]).isdisjoint(corpus.iloc[j]["group_id"]))
            self.assertEqual(set(corpus.iloc[i]["categorie_candidate"]), set(CATEGORIES))
            self.assertEqual(set(corpus.iloc[j]["categorie_candidate"]), set(CATEGORIES))
        np.testing.assert_array_equal(np.sort(np.concatenate([j for _, j in cv])), np.arange(len(corpus)))

    def test_probabilites_et_top_3(self):
        for texte in (TEXTE, "Erreur 809 : le VPN ne se connecte plus.", "Impossible de recevoir les e-mails dans Outlook."):
            with self.subTest(texte=texte):
                probas = self.modele.probabilites(texte)
                self.assertEqual(tuple(probas), CATEGORIES)
                self.assertAlmostEqual(sum(probas.values()), 1.0)
                self.assertTrue(all(0 <= p <= 1 for p in probas.values()))
                np.testing.assert_allclose(
                    list(probas.values()), self.modele.classifieur.predict_proba([texte])[0]
                )
                top = self.modele.top_categories(texte)
                self.assertEqual(len(top), 3)
                self.assertEqual([x.confiance for x in top], sorted(probas.values(), reverse=True)[:3])
                self.assertEqual(top[0].categorie, self.modele.classifieur.predict([texte])[0])

    def test_artefact_modifie_refuse_avant_chargement(self):
        with TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "modele.joblib"
            chemin.write_bytes(b"fichier experimental altere")
            chemin.with_suffix(".json").write_text(json.dumps(self.metadata), encoding="utf-8")
            config = ConfigurationClassification(
                mode=ModeClassification.EXPERIMENTAL, chemin_modele_categorie=chemin,
            )
            with patch("modules.classification.joblib.load") as chargeur:
                with self.assertRaisesRegex(classification.ErreurModele, "Empreinte invalide"):
                    classification.charger_modele_categorie(config)
                chargeur.assert_not_called()

    def test_refus_de_lecture_ne_bloque_pas_le_chargement_suivant(self):
        ouvrir = Path.open
        for suffixe, message in ((".json", "Accès en lecture refusé aux métadonnées"),
                                 (".joblib", "Le fichier du modèle n’est pas lisible")):
            with self.subTest(fichier=suffixe), TemporaryDirectory() as dossier:
                chemin = Path(dossier) / "modele_categorie.joblib"
                for extension in (".json", ".joblib"):
                    chemin.with_suffix(extension).write_bytes(
                        MODELE_CATEGORIE_EXPERIMENTAL.with_suffix(extension).read_bytes()
                    )
                config = ConfigurationClassification(
                    mode=ModeClassification.EXPERIMENTAL, chemin_modele_categorie=chemin,
                )

                def ouvrir_avec_refus(fichier, *args, **kwargs):
                    if fichier == chemin.with_suffix(suffixe):
                        raise PermissionError(EACCES, "Permission denied", str(fichier))
                    return ouvrir(fichier, *args, **kwargs)

                with patch.object(Path, "open", ouvrir_avec_refus):
                    with self.assertRaisesRegex(classification.ErreurModele, message) as erreur:
                        classification.charger_modele_categorie(config)
                self.assertIsInstance(erreur.exception.__cause__, PermissionError)
                self.assertEqual(erreur.exception.__cause__.errno, EACCES)
                self.assertNotIn(str(dossier), str(erreur.exception))

                modele = classification.charger_modele_categorie(config)
                self.assertEqual(modele.predire(TEXTE).categorie, "Impression")
                self.assertIs(classification.charger_modele_categorie(config), modele)

    def test_artifact_absent_route_vers_une_validation_humaine(self):
        with TemporaryDirectory() as dossier:
            config = ConfigurationClassification(
                mode=ModeClassification.EXPERIMENTAL,
                chemin_modele_categorie=Path(dossier) / "absent.joblib",
            )
            res = MoteurClassification(config).analyser(TEXTE)
            self.assertIsNone(res.version_modele)
            self.assertIsNone(res.categorie_ml)
            self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)

    def test_contrat_streamlit_historique(self):
        cat, prio = (joblib.load(p) for p in (MODELE_CATEGORIE_HISTORIQUE, MODELE_PRIORITE_HISTORIQUE))
        for texte in (TEXTE, "Merci. Mon compte Windows est verrouillé depuis ce matin.", "Le VPN renvoie l'erreur 809."):
            corps = classification.nettoyer_texte(texte)
            p_cat, p_prio = cat.predict_proba([corps])[0], prio.predict_proba([corps])[0]
            i, j = p_cat.argmax(), p_prio.argmax()
            with self.subTest(texte=texte):
                self.assertEqual(classification.classer_ticket(texte), {
                    "categorie": str(cat.classes_[i]),
                    "confiance_categorie": float(p_cat[i]),
                    "priorite": str(prio.classes_[j]),
                    "confiance_priorite": float(p_prio[j]),
                    "a_verifier": p_cat[i] < 0.60,
                })
        hist = classification.charger_modele_categorie(ConfigurationClassification())
        self.assertTrue(hist.version_modele.startswith("historique-"))
        self.assertIsNone(hist.calibration)


class TestRoutageSimule(unittest.TestCase):
    def setUp(self):
        self.moteur = MoteurClassification(ConfigurationClassification(
            mode=ModeClassification.EXPERIMENTAL, gemini_active=True,
        ))
        self.modele = Mock(version_modele="test")
        self.modele.top_categories.return_value = (
            classification.PropositionCategorie("Impression", 0.59),
            classification.PropositionCategorie("Matériel", 0.20),
            classification.PropositionCategorie("Logiciels et applications", 0.10),
        )
        chargeur = patch("modules.routage.charger_modele_categorie", return_value=self.modele)
        priorite = patch("modules.routage.predire_priorite_historique", return_value=("Basse", 0.44))
        self.chargeur = chargeur.start()
        self.priorite = priorite.start()
        self.addCleanup(chargeur.stop)
        self.addCleanup(priorite.stop)

    def test_seuils_et_egalite(self):
        for seuil in (SEUIL_EXPERIMENTAL, SEUIL_COMPARAISON):
            for score, attendu in (
                (nextafter(seuil, 0), DecisionRoutage.GEMINI_RECOMMANDE),
                (seuil, DecisionRoutage.ML_ACCEPTE),
                (nextafter(seuil, 1), DecisionRoutage.ML_ACCEPTE),
            ):
                with self.subTest(seuil=seuil, score=score):
                    obtenu, _ = decider_routage(score, seuil, gemini_active=True, gemini_disponible=True)
                    self.assertEqual(obtenu, attendu)

    def test_confiance_invalide(self):
        for score in (None, float("nan"), -0.1, 1.1):
            obtenu, _ = decider_routage(score, 0.60, gemini_active=True, gemini_disponible=True)
            self.assertEqual(obtenu, DecisionRoutage.VALIDATION_HUMAINE)

    def test_description_vide_ou_insuffisante(self):
        service = Mock()
        for texte in ("", " \n\t ", "??!", "ok", "809"):
            with self.subTest(texte=texte):
                res = self.moteur.analyser(texte, service_gemini=service)
                self.assertIsNone(res.categorie_ml)
                self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)
                self.assertEqual(res.priorite_metier, A_VERIFIER)
        self.chargeur.assert_not_called()
        self.priorite.assert_not_called()
        service.assert_not_called()
        self.assertTrue(classification.classer_ticket("")["a_verifier"])

    def test_conseil_gemini_sans_adaptateur(self):
        res = self.moteur.analyser(TEXTE, gemini_disponible=True)
        self.assertEqual(res.decision_routage, DecisionRoutage.GEMINI_RECOMMANDE)
        self.assertIsNone(res.categorie_gemini)
        self.assertEqual(res.categorie_proposee, "Impression")
        self.assertEqual(res.statut_validation, StatutValidation.A_VALIDER)

    def test_gemini_indisponible_conserve_le_ml(self):
        res = self.moteur.analyser(TEXTE)
        self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)
        self.assertEqual(res.categorie_ml, "Impression")
        self.assertEqual(res.categorie_proposee, "Impression")

    def test_gemini_desactive_ou_ml_accepte(self):
        service = Mock(return_value="Réseau et VPN")
        desactive = MoteurClassification(ConfigurationClassification(gemini_active=False))
        res = desactive.analyser(TEXTE, gemini_disponible=True, service_gemini=service)
        self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)
        self.modele.top_categories.return_value = (
            classification.PropositionCategorie("Impression", 0.60),
        )
        res = self.moteur.analyser(TEXTE, service_gemini=service)
        self.assertEqual(res.decision_routage, DecisionRoutage.ML_ACCEPTE)
        self.assertEqual(res.statut_validation, StatutValidation.A_VALIDER)
        service.assert_not_called()

    def test_concordance_ou_desaccord_gemini_exige_une_validation(self):
        for categorie in ("Impression", "Réseau et VPN"):
            with self.subTest(categorie=categorie):
                service = Mock(return_value=categorie)
                res = self.moteur.analyser(TEXTE, service_gemini=service)
                service.assert_called_once_with(TEXTE)
                self.assertEqual(res.categorie_gemini, categorie)
                self.assertEqual(res.categorie_ml, "Impression")
                self.assertEqual(res.categorie_proposee, "Impression")
                self.assertIsNone(res.categorie_validee)
                self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)
                self.assertEqual(res.statut_validation, StatutValidation.A_VALIDER)

    def test_echec_et_reponse_invalide_du_service(self):
        for service in (Mock(side_effect=TimeoutError), Mock(return_value="Autre"), Mock(return_value=None)):
            with self.subTest(service=service):
                res = self.moteur.analyser(TEXTE, service_gemini=service)
                self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)
                self.assertEqual(res.categorie_proposee, "Impression")
                self.assertIsNone(res.categorie_gemini)

    def test_echec_du_modele_categorie_ne_consulte_pas_gemini(self):
        self.chargeur.side_effect = classification.ErreurModele("Artefact indisponible")
        service = Mock()
        res = self.moteur.analyser(TEXTE, impact="Fort", urgence="Haute", service_gemini=service)
        self.assertEqual(res.decision_routage, DecisionRoutage.VALIDATION_HUMAINE)
        self.assertIsNone(res.categorie_ml)
        self.assertEqual(res.priorite_ml, "Basse")
        self.assertEqual(res.priorite_metier, "Haute")
        service.assert_not_called()

    def test_echec_du_modele_priorite_conserve_la_regle_metier(self):
        self.priorite.side_effect = classification.ErreurModele("Modèle priorité absent")
        res = self.moteur.analyser(TEXTE, impact="Fort", urgence="Moyenne")
        self.assertIsNone(res.priorite_ml)
        self.assertEqual(res.priorite_metier, "Haute")
        self.assertEqual(res.categorie_ml, "Impression")
        self.assertIsNotNone(res.motif_priorite_ml)

    def test_saisie_explicite_technicien(self):
        proposition = self.moteur.analyser(TEXTE, impact="Faible", urgence="Haute")
        final = valider_par_technicien(
            proposition, technicien="Technicien de test", categorie="Matériel", priorite="Haute",
        )
        self.assertEqual(proposition.statut_validation, StatutValidation.A_VALIDER)
        self.assertIsNone(proposition.priorite_finale)
        self.assertEqual(final.statut_validation, StatutValidation.VALIDE_TECHNICIEN)
        self.assertEqual(final.categorie_ml, "Impression")
        self.assertEqual(final.categorie_validee, "Matériel")
        self.assertEqual((final.priorite_ml, final.priorite_metier, final.priorite_finale), ("Basse", "Moyenne", "Haute"))
        with self.assertRaises(ValueError):
            valider_par_technicien(proposition, technicien="", categorie="Matériel", priorite="Haute")
        self.assertEqual(json.loads(json.dumps(final.en_dict()))["priorite_finale"], "Haute")


class TestPrioriteMetier(unittest.TestCase):
    def test_neuf_cases(self):
        attendu = (
            ("Basse", "Basse", "Moyenne"),
            ("Basse", "Moyenne", "Haute"),
            ("Moyenne", "Haute", "Haute"),
        )
        for impact, niveaux in zip(("Faible", "Modéré", "Fort"), attendu):
            for urgence, priorite in zip(("Faible", "Moyenne", "Haute"), niveaux):
                with self.subTest(impact=impact, urgence=urgence):
                    self.assertEqual(calculer_priorite(impact, urgence), priorite)

    def test_axes_inconnus(self):
        for impact, urgence in ((None, "Haute"), ("Fort", None), ("inconnu", "Haute"), ("Modéré", "inconnue"), ("", "")):
            with self.subTest(impact=impact, urgence=urgence):
                self.assertEqual(calculer_priorite(impact, urgence), A_VERIFIER)
