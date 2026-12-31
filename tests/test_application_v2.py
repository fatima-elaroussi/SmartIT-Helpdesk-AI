"""Parcours Streamlit V2 sur copies temporaires, avec fournisseurs simulés."""

from contextlib import closing
from dataclasses import replace
from io import BytesIO
import json
from os import environ
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from google.genai import errors
from PIL import Image
from streamlit.testing.v1 import AppTest

from modules.assistance_hybride import MoteurHybride
from modules.audio import ResultatTranscription, StatutAudio
from modules.base_v2 import BaseTicketsV2, ouvrir_sqlite
from modules.classification import ErreurModele, charger_modele_categorie
from modules.configuration import RACINE_PROJET, ConfigurationClassification, ModeClassification
from modules.gemini_v2 import StatutGemini
from modules.vision import ObservationsVision, QualiteTexteVision, ResultatVision
from scripts.migrer_sqlite_v2 import migrer_vers_copie
from scripts.smoke_test_vision import creer_capture_fictive
from test_base_v2 import TEXTE, _historique_v1


TICKET_VPN_809_COMPLET = (
    "Depuis ce matin, je n'arrive plus à me connecter au VPN de mon entreprise. Windows affiche le code d'erreur 809. "
    "Ma connexion Internet fonctionne, mais je ne peux plus accéder aux applications internes."
)


class TestApplicationV2(unittest.TestCase):
    def setUp(self):
        dossier = Path(self.enterContext(TemporaryDirectory()))
        source, self.destination, sauvegarde = [dossier / f"{n}.db" for n in ("v1", "v2", "avant")]
        _historique_v1(source)
        with closing(ouvrir_sqlite(source)) as c:
            c.execute("DELETE FROM tickets")
        migrer_vers_copie(source, self.destination, sauvegarde)
        self.repo = BaseTicketsV2(self.destination)
        self.enterContext(patch.dict(environ, {
            "SMARTIT_V2_DB_PATH": str(self.destination),
            "SMARTIT_GEMINI_MODELE": "modele-gemini-fictif", "SMARTIT_GEMINI_MODELE_VISION": "modele-vision-fictif",
            "SMARTIT_GEMINI_TENTATIVES": "1", "SMARTIT_GEMINI_DELAI_MS": "15000",
            "SMARTIT_GEMINI_CLASSIFICATION_ACTIVE": "0", "SMARTIT_GEMINI_ASSISTANCE_ACTIVE": "0",
            "SMARTIT_GEMINI_VISION_ACTIVE": "0", "SMARTIT_AUDIO_ACTIVE": "0",
            "SMARTIT_AUDIO_MODELE": "whisper-large-v3", "SMARTIT_AUDIO_DELAI_MS": "30000",
            "GOOGLE_API_KEY": "", "GEMINI_API_KEY": "cle-gemini-test", "GROQ_API_KEY": "cle-groq-test",
        }))
        self.transport = self.enterContext(patch("modules.application_v2.appeler_sdk", side_effect=AssertionError("Transport non autorisé")))
        self.enterContext(patch("modules.vision.genai.Client", side_effect=AssertionError("Vision réel interdit")))
        self.enterContext(patch("modules.audio.Groq", side_effect=AssertionError("Groq réel interdit")))
        self.app = AppTest.from_file(RACINE_PROJET / "app_v2.py", default_timeout=20)

    def _run(self):
        self.app.run()
        self.assertFalse(self.app.exception)

    def _page(self, page):
        self.app.radio(key="navigation").set_value(page)
        self._run()

    def _confirmer(self):
        case = next(c for c in self.app.checkbox if c.label == "Je confirme cette description")
        case.check()
        self._run()

    def _remplir_texte(self, texte=TEXTE):
        self.app.text_area(key="b0_texte_saisie").set_value(texte)
        self._run()
        self._confirmer()

    def _creer_texte(self):
        self._remplir_texte()
        self.app.button(key="lancer_analyse").click()
        self._run()
        self.app.button(key="creer_ticket").click()
        self._run()
        return self.repo.lister_tickets()[0]["id"]

    def test_changer_statut_alias_compose(self):
        self._run()
        ticket = self._creer_texte()
        self._page("Espace technicien")
        propositions = {m.label: m.value for m in self.app.metric}
        analyse = self.repo.historique_ticket(ticket)["analyses"][-1]
        self.assertEqual(propositions["Catégorie proposée"], analyse["categorie_proposee"])
        self.assertEqual(propositions["Priorité proposée"], analyse["priorite_metier"])
        next(c for c in self.app.selectbox if c.label == "Nouveau statut").set_value("En cours")
        self.app.text_input(key=f"acteur_statut_{ticket}").set_value("  Équipe  d’appui-2 ")
        next(b for b in self.app.button if b.label == "Appliquer le statut").click()
        self._run()
        self.assertFalse(self.app.error)
        self.assertEqual(self.repo.consulter_ticket(ticket)["statut"], "En cours")
        evenements = self.repo.historique_ticket(ticket)["evenements"]
        self.assertEqual(evenements[-1]["acteur"], "Équipe d’appui-2")
        self.assertIsNone(evenements[-1]["motif"])
        for alias in ("   ", "a@example.org", "a" * 65, "gsk_" + "x" * 40):
            with self.assertRaises(ValueError):
                self.repo.changer_statut(ticket, "Nouveau", technicien=alias, motif="Test de refus")
        self.assertEqual(self.repo.consulter_ticket(ticket)["statut"], "En cours")
        self.transport.assert_not_called()

    def test_trois_espaces_et_dashboard_vide(self):
        self._run()
        self.assertIn("Déclaration d’incident", [h.value for h in self.app.header])
        self.assertTrue(self.app.button(key="lancer_analyse").disabled)
        self._page("Espace technicien")
        self.assertTrue(any("démonstratif" in e.value for e in self.app.warning))
        self.assertTrue(any("aucun ticket" in e.value for e in self.app.info))
        self._page("Tableau de bord")
        self.assertEqual({m.label: m.value for m in self.app.metric}["Total"], "0")
        self.assertTrue(any("Aucun incident" in e.value for e in self.app.info))
        self.transport.assert_not_called()

    def test_creation_reruns_navigation_et_validation(self):
        self._run()
        ticket = self._creer_texte()
        self._run()
        self.assertEqual(len(self.repo.lister_tickets()), 1)
        avant = self.repo.historique_ticket(ticket)["analyses"][0]
        self.assertEqual(avant["version_modele_ml"], "v2-exp-001")
        self._page("Tableau de bord")
        sous_titres = [s.value for s in self.app.subheader]
        self.assertIn("Catégorie au dossier", sous_titres)
        self.assertIn("Priorité au dossier", sous_titres)
        self.assertEqual(self.repo.indicateurs()["repartition_categorie_dossier"], [(avant["categorie_ml"], "proposee", 1)])
        self._page("Espace technicien")
        self.app.text_input(key=f"alias_{ticket}").set_value("tech-test")
        self.app.selectbox(key=f"categorie_{ticket}").set_value("Logiciels et applications")
        self.app.selectbox(key=f"priorite_{ticket}").set_value("Haute")
        self.app.text_area(key=f"justification_{ticket}").set_value("Arbitrage effectué pour le test.")
        self.app.checkbox(key=f"resoudre_{ticket}").check()
        next(b for b in self.app.button if b.label == "Enregistrer la décision").click()
        self._run()
        courant = self.repo.consulter_ticket(ticket)
        self.assertEqual((courant["statut"], courant["categorie"]), ("Résolu", "Logiciels et applications"))
        self.assertEqual(self.repo.historique_ticket(ticket)["analyses"], [avant])
        self._page("Tableau de bord")
        metrics = {m.label: m.value for m in self.app.metric}
        self.assertEqual(metrics["Total"], "1")
        self.assertEqual(metrics["Résolus"], "1")
        self.assertEqual(self.repo.indicateurs()["tickets_corriges"], 1)
        self.assertEqual(self.repo.indicateurs()["par_categorie_validee_v2"], {"Logiciels et applications": 1})
        self.transport.assert_not_called()

    def test_modification_invalide_l_analyse_sans_rejouer_le_moteur(self):
        self._run()
        self._remplir_texte()
        self.app.button(key="lancer_analyse").click()
        self._run()
        self.assertIsNotNone(self.app.session_state["analyse_active"])
        self._page("Tableau de bord")
        self._page("Déclaration d’incident")
        self.assertTrue(any(b.key == "creer_ticket" for b in self.app.button))
        self.app.text_area(key="b0_texte_saisie").set_value("Outlook ne reçoit plus de messages.")
        self._run()
        self.assertFalse(any(b.key == "creer_ticket" for b in self.app.button))
        self.assertEqual(self.repo.indicateurs()["total"], 0)
        self.transport.assert_not_called()

    def test_gemini_indisponible_sans_relance_de_l_interface(self):
        self.transport.side_effect = httpx.ConnectError("message fournisseur simulé")
        with patch.dict(environ, {"SMARTIT_GEMINI_CLASSIFICATION_ACTIVE": "1"}):
            self._run()
            self._remplir_texte()
            self.transport.assert_not_called()
            next(c for c in self.app.checkbox if "Autoriser Gemini à traiter" in c.label).check()
            self._run()
            self.transport.assert_not_called()
            self.app.button(key="lancer_analyse").click()
            self._run()
            self._run()
        self.transport.assert_called_once()
        resultat = self.app.session_state["analyse_active"][1]
        self.assertEqual(resultat.analyse.proposition_gemini.statut, StatutGemini.ERREUR_RESEAU)
        self.assertEqual(resultat.reponses_gemini, 0)
        self.assertEqual(resultat.analyse.classification.categorie_ml, "Réseau et VPN")

    def test_assistance_gemini_affiche_diagnostic_questions_et_sources_retenues(self):
        diagnostic = "La passerelle du VPN pourrait être inaccessible."
        question = "Le problème apparaît-il sur un autre réseau ?"
        self.transport.side_effect = None
        self.transport.return_value = json.dumps({
            "diagnostic_probable": diagnostic,
            "fiches_retenues": ["NET-01"],
            "informations_manquantes": [question],
        })
        with patch.dict(environ, {"SMARTIT_GEMINI_ASSISTANCE_ACTIVE": "1"}):
            self._run()
            self._remplir_texte(TICKET_VPN_809_COMPLET)
            self.app.button(key="lancer_analyse").click()
            self._run()
            self.transport.assert_not_called()
            self.assertTrue(any("Autorisation de traitement" in info.value for info in self.app.info))
            next(c for c in self.app.checkbox if "Autoriser Gemini à traiter" in c.label).check()
            self._run()
            self.transport.assert_not_called()
            self.app.button(key="lancer_analyse").click()
            self._run()
            self._run()

        self.transport.assert_called_once()
        requete = json.loads(self.transport.call_args.args[2])
        self.assertEqual(requete["ticket"], TICKET_VPN_809_COMPLET)
        self.assertEqual([f["kb_id"] for f in requete["fiches"]], ["NET-01", "NET-05"])
        self.assertTrue(all("source_url" not in fiche for fiche in requete["fiches"]))
        resultat = self.app.session_state["analyse_active"][1]
        aide = resultat.analyse.assistance_proposee
        self.assertEqual(aide.statut, StatutGemini.PROPOSITION)
        self.assertEqual(resultat.reponses_gemini, 1)
        self.assertEqual(resultat.analyse.classification.categorie_ml, "Réseau et VPN")
        self.assertEqual([s.kb_id for s in aide.sources_utilisees], ["NET-01"])
        self.assertIn("Assistance intelligente", [s.value for s in self.app.subheader])
        self.assertIn("Solutions similaires", [s.value for s in self.app.subheader])
        textes = [t.value for t in self.app.text]
        self.assertIn(f"Hypothèse à confirmer. {diagnostic}", textes)
        self.assertIn(f"• {question}", textes)
        self.assertIn(aide.solutions_proposees[0].solution, textes)
        self.assertIn(aide.precautions[0].texte, textes)
        self.assertTrue(any("Validation humaine requise" in c.value for c in self.app.caption))
        references = [b.proto for b in self.app.get("link_button") if b.proto.label.startswith("NET-")]
        self.assertIn(
            ("NET-01", aide.sources_utilisees[0].source_url),
            [(b.label.split(" · ")[0], b.url) for b in references])
        self.assertTrue(any("NET-05" in p.label for p in self.app.get("expander")))

        self.enterContext(patch.dict(environ, {"SMARTIT_GEMINI_ASSISTANCE_ACTIVE": "1"}))
        appels = self.transport.call_count
        self.app.button(key="creer_ticket").click()
        self._run()
        self._run()
        self.assertTrue(any(diagnostic in t.value for t in self.app.text))
        self.assertFalse(any(b.label == "Créer le ticket" for b in self.app.button))
        ticket, = self.repo.lister_tickets()
        compte = json.loads(ticket["assistance_json"])
        self.assertIn(question, compte["questions"])
        self.assertTrue(compte["fiches"][0]["retenue"])
        self.assertNotIn("code_http", compte)
        self._page("Espace technicien")
        self.assertTrue(any(diagnostic in t.value for t in self.app.text))
        cle = f"reponse_{ticket['id']}"
        self.assertEqual(self.app.text_area(key=cle).value, compte["brouillon"])
        self.app.text_area(key=cle).set_value("Modification locale")
        self._run()
        self._page("Tableau de bord")
        self._page("Espace technicien")
        self.assertEqual(self.app.text_area(key=cle).value, "Modification locale")
        self.assertEqual(self.transport.call_count, appels)

    def test_assistance_historique_filtrage_et_ancien_format(self):
        from modules.compte_rendu import relire
        ancien = relire(json.dumps({"resume": "VPN bloqué pour a@example.org", "etapes": ["Vérifier le réseau."],
                                    "prompt": "non conservé", "cause_probable": "Connexion instable"}))
        self.assertNotIn("a@example.org", str(ancien))
        self.assertNotIn("non conservé", str(ancien))
        self.assertIn("Vérifier le réseau.", ancien["brouillon"])
        self.assertIsNone(relire("{}"))

    def test_graphiques_avec_valeurs_manquantes(self):
        from modules.tableau_de_bord_v2 import _graphiques
        cat, pie, statut = _graphiques(dict(
            repartition_categorie_dossier=[("Matériel", "historique", 2), ("Matériel", "validee", 1)],
            repartition_priorite_dossier=[(None, "manquante", 3)], par_statut={"Nouveau": 3}))
        self.assertEqual(list(cat.data[0].y), [3])
        self.assertEqual(list(pie.data[0].labels), ["À vérifier"])
        self.assertEqual(list(pie.data[0].values), [3])
        self.assertEqual(statut.layout.yaxis.dtick, 1)

    def test_ancien_dossier_reponse_conservee(self):
        with closing(ouvrir_sqlite(self.destination)) as db:
            db.execute("INSERT INTO tickets (texte, reponse_finale, assistance_json) VALUES (?, ?, ?)",
                       ("Ticket historique", "Réponse enregistrée", "ancien format"))
            db.commit()
        self._run()
        self._page("Espace technicien")
        self.assertTrue(any("Aucun compte rendu" in t.value for t in self.app.info))
        self.assertTrue(any(t.value == "Réponse enregistrée" for t in self.app.text_area))
        self.transport.assert_not_called()

    def test_assistance_indisponible_affiche_motif_sans_perdre_le_rag(self):
        self.transport.side_effect = [
            json.dumps({"categorie": "Réseau et VPN", "justification": "Le ticket concerne le VPN Windows."}),
            errors.ServerError(503, {"message": "Texte fournisseur privé simulé"}),
        ]
        with patch.dict(environ, {
            "SMARTIT_GEMINI_CLASSIFICATION_ACTIVE": "1", "SMARTIT_GEMINI_ASSISTANCE_ACTIVE": "1",
        }):
            self._run()
            self._remplir_texte()
            next(c for c in self.app.checkbox if "Autoriser Gemini à traiter" in c.label).check()
            self._run()
            self.app.button(key="lancer_analyse").click()
            self._run()

        r = self.app.session_state["analyse_active"][1]
        self.assertEqual(self.transport.call_count, 2)
        self.assertEqual(r.reponses_gemini, 2)
        self.assertEqual(r.analyse.proposition_gemini.statut, StatutGemini.PROPOSITION)
        self.assertEqual(r.analyse.assistance_proposee.statut, StatutGemini.INDISPONIBLE)
        self.assertEqual(r.analyse.assistance_proposee.code_http, 503)
        self.assertFalse(r.analyse.assistance_proposee.sources_utilisees)
        self.assertEqual(json.loads(self.transport.call_args.args[2])["fiches"][0]["kb_id"], "NET-01")
        self.assertTrue(any("NET-01" in p.label and "50.0%" in p.label for p in self.app.get("expander")))
        self.assertTrue(any("Service Gemini temporairement indisponible" in info.value for info in self.app.info))
        self.assertFalse(any("Fiche retenue pour le diagnostic" in c.value for c in self.app.caption))
        self.assertEqual(r.analyse.assistance_proposee.code_http, 503)
        self.assertNotIn("Texte fournisseur privé simulé", repr(self.app))

    def test_audio_avec_consentement_et_edition(self):
        fichier = SimpleNamespace(name="ticket.wav", size=5, getvalue=lambda: b"audio")
        transcription = ResultatTranscription(StatutAudio.TRANSCRIT, "whisper-large-v3", 0.1, texte_transcrit=TEXTE)
        with patch.dict(environ, {"SMARTIT_AUDIO_ACTIVE": "1"}), patch("streamlit.file_uploader", return_value=fichier):
            with patch("modules.audio.transcrire_audio", return_value=transcription) as transcrire:
                self._run()
                self.app.radio(key="b0_modalite").set_value("audio")
                self._run()
                self.assertTrue(self.app.get("audio_input"))
                self.app.radio(key="b0_audio_source").set_value("Fichier audio")
                self._run()
                self.assertTrue(self.app.button(key="b0_audio_transcrire").disabled)
                next(c for c in self.app.checkbox if "enregistrement à Groq" in c.label).check()
                self._run()
                transcrire.assert_not_called()
                self.app.button(key="b0_audio_transcrire").click()
                self._run()
                self._run()
                transcrire.assert_called_once()
        self.assertEqual(self.app.text_area(key="b0_audio_saisie").value, TEXTE)
        self.transport.assert_not_called()

    def test_delai_audio_specifique_et_repli_manuel_local(self):
        fichier = SimpleNamespace(name="ticket.wav", size=5, getvalue=lambda: b"audio")
        echec = ResultatTranscription(
            StatutAudio.DELAI_LECTURE, "whisper-large-v3", 60, duree_audio_s=16,
            erreur="Délai dépassé en attendant la réponse de Groq.",
        )
        with patch.dict(environ, {"SMARTIT_AUDIO_ACTIVE": "1"}), patch("streamlit.file_uploader", return_value=fichier):
            with patch("modules.audio.transcrire_audio", return_value=echec) as transcrire:
                self._run()
                self.app.radio(key="b0_modalite").set_value("audio")
                self._run()
                self.app.radio(key="b0_audio_source").set_value("Fichier audio")
                self._run()
                next(c for c in self.app.checkbox if "enregistrement à Groq" in c.label).check()
                self._run()
                transcrire.assert_not_called()
                self.app.button(key="b0_audio_transcrire").click()
                self._run()
                self.assertTrue(any(
                    "en attendant la réponse de Groq" in message.value
                    and "saisir la description manuellement" in message.value
                    for message in self.app.warning
                ))
                self.app.text_area(key="b0_audio_saisie").set_value(TEXTE)
                self._run()
                self._confirmer()
                self.app.button(key="lancer_analyse").click()
                self._run()
                transcrire.assert_called_once()
        resultat = self.app.session_state["analyse_active"][1]
        self.assertEqual(resultat.statut_extraction, "rejetee")
        self.assertEqual(resultat.analyse.classification.categorie_ml, "Réseau et VPN")
        self.transport.assert_not_called()

    def test_image_masquee_et_repli_manuel(self):
        octets = creer_capture_fictive()
        fichier = SimpleNamespace(name="test.png", size=len(octets), getvalue=lambda: octets)
        rejet = ResultatVision(StatutGemini.REPONSE_INVALIDE, "modele-fictif", message="Extraction rejetée.")
        with patch.dict(environ, {"SMARTIT_GEMINI_VISION_ACTIVE": "1"}), patch("streamlit.file_uploader", return_value=fichier):
            with patch("modules.vision.analyser_image", return_value=rejet) as vision:
                self._run()
                self.app.radio(key="b0_modalite").set_value("image")
                self._run()
                self.assertTrue(self.app.button(key="b0_image_vision").disabled)
                next(b for b in self.app.button if b.label == "Appliquer le masque").click()
                self._run()
                next(c for c in self.app.checkbox if "J’ai vérifié" in c.label).check()
                next(c for c in self.app.checkbox if "aperçu à Gemini" in c.label).check()
                self._run()
                vision.assert_not_called()
                self.app.button(key="b0_image_vision").click()
                self._run()
                self._run()
                vision.assert_called_once()
                apercu = vision.call_args.args[0]
                self.assertEqual(apercu.nombre_zones_masquees, 1)
                with Image.open(BytesIO(apercu.donnees)) as image:
                    self.assertEqual(image.getpixel((1, 1)), (0, 0, 0))
                self.app.text_area(key="b0_image_saisie").set_value(TEXTE)
                self._run()
                self._confirmer()
                self.app.button(key="lancer_analyse").click()
                self._run()
                self.app.button(key="creer_ticket").click()
                self._run()
        ticket = self.repo.lister_tickets()[0]
        self.assertEqual((ticket["modalite"], ticket["statut_extraction"]), ("image", "rejetee"))
        self.transport.assert_not_called()

    def test_image_unicode_corrompue_exige_reprise_et_confirmation(self):
        brut = (Path(__file__).parent / "fixtures/vision_vpn_809_structure_valide_unicode.json").read_text(encoding="utf-8")
        octets = creer_capture_fictive()
        fichier = SimpleNamespace(name="test.png", size=len(octets), getvalue=lambda: octets)
        with patch.dict(environ, {
            "SMARTIT_GEMINI_VISION_ACTIVE": "1", "SMARTIT_GEMINI_CLASSIFICATION_ACTIVE": "1",
            "SMARTIT_GEMINI_ASSISTANCE_ACTIVE": "1",
        }), patch("streamlit.file_uploader", return_value=fichier), patch("modules.vision.genai.Client") as client:
            generation = client.return_value.__enter__.return_value.models.generate_content
            generation.return_value.text = brut
            self._run()
            self.app.radio(key="b0_modalite").set_value("image")
            self._run()
            # A previously typed description must not be reused automatically.
            self.app.text_area(key="b0_image_saisie").set_value(TEXTE)
            self._run()
            self._confirmer()
            next(c for c in self.app.checkbox if "J’ai vérifié" in c.label).check()
            next(c for c in self.app.checkbox if "aperçu à Gemini" in c.label).check()
            self._run()
            self.app.button(key="b0_image_vision").click()
            self._run()
            generation.assert_called_once()
            extraction = self.app.session_state["b0_image_extraction"]
            self.assertTrue(extraction.json_structure_valide)
            self.assertEqual(extraction.qualite_texte, QualiteTexteVision.CORRECTION_REQUISE)
            self.assertEqual(extraction.caracteres_suspects, ("U+0083",))
            self.assertEqual(extraction.observations.codes_erreur_normalises, ("809",))
            self.assertEqual(self.app.text_area(key="b0_image_saisie").value, "")
            self.assertTrue(any("U+0083" in e.value for e in self.app.warning))
            self.assertTrue(any("Structure JSON · Valide" in c.value for c in self.app.caption))
            self.assertTrue(any("[U+0083]" in t.value for t in self.app.text))
            self.assertTrue(self.app.button(key="lancer_analyse").disabled)

            def correction():
                return next(c for c in self.app.checkbox if "saisi manuellement" in c.label)

            def confirmation():
                return next(c for c in self.app.checkbox if c.label == "Je confirme cette description")

            for texte_non_corrige in (extraction.observations.description_synthetique, TEXTE + "\u0083"):
                self.app.text_area(key="b0_image_saisie").set_value(texte_non_corrige)
                self._run()
                self.assertTrue(correction().disabled)
                self.assertTrue(confirmation().disabled)
                self.assertTrue(self.app.button(key="lancer_analyse").disabled)

            self.app.text_area(key="b0_image_saisie").set_value(TEXTE)
            self._run()
            self.assertFalse(correction().disabled)
            self.assertTrue(confirmation().disabled)
            self.assertTrue(self.app.button(key="lancer_analyse").disabled)
            correction().check()
            self._run()
            self.assertFalse(confirmation().disabled)
            self.assertTrue(self.app.button(key="lancer_analyse").disabled)
            self._confirmer()
            self.assertFalse(self.app.button(key="lancer_analyse").disabled)
            # Changing the corrected description invalidates both approvals.
            corrige = TEXTE + " Le tunnel VPN ne peut pas être établi."
            self.app.text_area(key="b0_image_saisie").set_value(corrige)
            self._run()
            self.assertFalse(correction().value)
            self.assertTrue(confirmation().disabled)
            self.assertTrue(self.app.button(key="lancer_analyse").disabled)
            correction().check()
            self._run()
            self._confirmer()
            self.app.button(key="lancer_analyse").click()
            self._run()
            resultat = self.app.session_state["analyse_active"][1]
            self.assertEqual(resultat.statut_extraction, "rejetee")
            self.assertEqual(resultat.texte_confirme, corrige)
            self.assertEqual(resultat.reponses_gemini, 0)
            self.assertEqual(resultat.analyse.classification.categorie_ml, "Réseau et VPN")
            self.assertIn("NET-01", [f.fiche.kb_id for f in resultat.analyse.recherche_rag.fiches])
            self.app.button(key="creer_ticket").click()
            self._run()
            ticket = self.repo.lister_tickets()[0]
            self.assertEqual((ticket["modalite"], ticket["statut_extraction"]), ("image", "rejetee"))
            generation.assert_called_once()
        self.transport.assert_not_called()

    def test_image_francaise_valide_conserve_la_prefill_et_la_confirmation(self):
        octets = creer_capture_fictive()
        fichier = SimpleNamespace(name="test.png", size=len(octets), getvalue=lambda: octets)
        description = "Le VPN Windows affiche l’erreur 809. Le tunnel n’a pas pu être établi."
        observations = ObservationsVision.model_validate({
            "texte_visible": "VPN Windows · Erreur 809\nLe tunnel VPN n'a pas pu être établi.",
            "messages_erreur": ["Le tunnel VPN n'a pas pu être établi."], "codes_erreur": ["809"],
            "logiciels_systemes": ["VPN Windows"], "symptomes_observables": [],
            "description_synthetique": description, "informations_manquantes": [], "incertitudes": [],
        })
        resultat = ResultatVision(StatutGemini.PROPOSITION, "modele-fictif", observations)
        with patch.dict(environ, {"SMARTIT_GEMINI_VISION_ACTIVE": "1"}), patch(
            "streamlit.file_uploader", return_value=fichier,
        ), patch("modules.vision.analyser_image", return_value=resultat) as vision:
            self._run()
            self.app.radio(key="b0_modalite").set_value("image")
            self._run()
            next(c for c in self.app.checkbox if "J’ai vérifié" in c.label).check()
            next(c for c in self.app.checkbox if "aperçu à Gemini" in c.label).check()
            self._run()
            self.app.button(key="b0_image_vision").click()
            self._run()
            self.assertEqual(self.app.text_area(key="b0_image_saisie").value, description)
            self.assertFalse(any("saisi manuellement" in c.label for c in self.app.checkbox))
            self.assertTrue(self.app.button(key="lancer_analyse").disabled)
            self._confirmer()
            self.app.button(key="lancer_analyse").click()
            self._run()
            analyse = self.app.session_state["analyse_active"][1]
            self.assertEqual(analyse.statut_extraction, "acceptee")
            self.assertEqual(analyse.texte_confirme, description)
            vision.assert_called_once()
        self.transport.assert_not_called()

    def test_atomicite_et_idempotence_sqlite(self):
        analyse = MoteurHybride().analyser(TEXTE)
        source = analyse.recherche_rag.fiches[0]
        invalide = replace(analyse, recherche_rag=replace(analyse.recherche_rag, fiches=(source, source)))
        options = {"modalite": "texte", "cle_creation": uuid4().hex, "confirmation_utilisateur": True, "reponses_gemini": 0}
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.creer_ticket_avec_analyse(TEXTE, invalide, **options)
        self.assertEqual(self.repo.indicateurs()["total"], 0)
        ticket_id = self.repo.creer_ticket_avec_analyse(TEXTE, analyse, **options)
        self.assertEqual(self.repo.creer_ticket_avec_analyse(TEXTE, analyse, **options), ticket_id)
        self.assertEqual(len(self.repo.historique_ticket(ticket_id)["analyses"]), 1)
        self.assertEqual(self.repo.indicateurs()["analyses_recours_gemini"], 0)

    def test_dashboard_recours_mesure_et_desaccord_simules(self):
        self.transport.side_effect = None
        self.transport.return_value = json.dumps({
            "categorie": "Logiciels et applications", "justification": "Proposition fictive du service simulé.",
        })
        with patch.dict(environ, {"SMARTIT_GEMINI_CLASSIFICATION_ACTIVE": "1"}):
            self._run()
            self._remplir_texte()
            next(c for c in self.app.checkbox if "Autoriser Gemini à traiter" in c.label).check()
            self._run()
            self.app.button(key="lancer_analyse").click()
            self._run()
            self.app.button(key="creer_ticket").click()
            self._run()
            self._page("Tableau de bord")
        self.transport.assert_called_once()
        mesures = self.repo.indicateurs()
        self.assertEqual((mesures["analyses_recours_mesure"], mesures["analyses_recours_gemini"]), (1, 1))
        self.assertEqual((mesures["avis_comparables"], mesures["desaccords"]), (1, 1))
        affichage = {m.label: m.value for m in self.app.metric}
        self.assertEqual(affichage["Recours Gemini texte"], "100.0%")
        self.assertEqual(affichage["Désaccords ML/Gemini"], "100.0%")

    def test_ticket_vpn_809_complet_avec_modele_et_fiches_reels(self):
        modele = charger_modele_categorie(ConfigurationClassification(mode=ModeClassification.EXPERIMENTAL))
        direct = modele.predire(TICKET_VPN_809_COMPLET)
        self._run()
        self.app.selectbox(key="b0_texte_impact").set_value("modéré")
        self.app.selectbox(key="b0_texte_urgence").set_value("haute")
        self._remplir_texte(TICKET_VPN_809_COMPLET)
        self.app.button(key="lancer_analyse").click()
        self._run()

        resultat = self.app.session_state["analyse_active"][1]
        self.assertEqual(resultat.texte_confirme, TICKET_VPN_809_COMPLET)
        self.assertEqual(resultat.analyse.classification.version_modele, "v2-exp-001")
        self.assertGreater(direct.confiance, 0.60)
        self.assertAlmostEqual(resultat.analyse.classification.confiance_ml, direct.confiance)
        self.assertEqual({m.label: m.value for m in self.app.metric}, {
            "Catégorie retenue": "Réseau et VPN", "Confiance ML": f"{direct.confiance:.1%}", "Priorité retenue": "Haute",
        })
        rag = resultat.analyse.recherche_rag
        self.assertEqual(rag.filtre_categorie, "Réseau et VPN")
        self.assertEqual(rag.fiches[0].fiche.kb_id, "NET-01")
        self.assertTrue(rag.fiches[0].score_sur_passage_erreur)
        self.assertGreaterEqual(rag.fiches[0].score, 0.30)
        fiches_affichees = [p.label for p in self.app.get("expander") if " · similarité " in p.label]
        self.assertEqual([p.split(" · ")[-2] for p in fiches_affichees], ["NET-01", "NET-05"])
        self.assertEqual(resultat.analyse.classification.version_modele, "v2-exp-001")
        self.assertEqual(resultat.reponses_gemini, 0)
        self.assertEqual(self.repo.indicateurs()["total"], 0)
        self.transport.assert_not_called()

    def test_erreur_ml_visible_et_relance_locale(self):
        self._run()
        self._remplir_texte(TICKET_VPN_809_COMPLET)
        with patch("modules.routage.charger_modele_categorie", side_effect=ErreurModele("Fichier du modèle introuvable.")):
            self.app.button(key="lancer_analyse").click()
            self._run()
        self.assertTrue(any("Fichier du modèle introuvable" in e.value for e in self.app.error))
        self.assertTrue(any("Modèle non chargé" in c.value for c in self.app.caption))
        self.assertEqual({m.label: m.value for m in self.app.metric}["Catégorie retenue"], "Indisponible")
        self.assertEqual(self.app.button(key="lancer_analyse").label, "Relancer l’analyse locale")
        self.app.button(key="lancer_analyse").click()
        self._run()
        self.assertEqual({m.label: m.value for m in self.app.metric}["Catégorie retenue"], "Réseau et VPN")
        self.transport.assert_not_called()
