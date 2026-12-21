"""Migration et gouvernance SmartIT sur bases temporaires uniquement."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from modules.assistance_hybride import MoteurHybride
from modules.base_v2 import BaseTicketsV2, ouvrir_sqlite
from modules.gemini_v2 import ClassificationGemini, StatutGemini
from scripts import migrer_sqlite_v2 as migration


TEXTE = "Le VPN Windows affiche l'erreur 809 lors de la connexion."


def _historique_v1(chemin: Path) -> None:
    with closing(sqlite3.connect(chemin, autocommit=True)) as c:
        c.executescript("""
            CREATE TABLE tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT, texte TEXT, categorie TEXT, priorite TEXT, confiance REAL,
                statut TEXT DEFAULT 'Nouveau', assistance_json TEXT, reponse_finale TEXT
            );
        """)
        c.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (3, "2025-01-01 09:00:00", "Ancienne description fictive.", "Messagerie", "Moyenne", 0.51,
             "Résolu", '{"resume": "Ancienne aide"}', "Réponse historique fictive."),
            (17, "2025-01-02 10:00:00", "Autre ticket fictif.", None, None, None, "Nouveau", None, None),
        ])


class TestMigrationSQLite(unittest.TestCase):
    def setUp(self):
        self.dossier = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.dossier / "original.db"
        self.destination = self.dossier / "copie_v2.db"
        self.sauvegarde = self.dossier / "avant_v2.db"
        _historique_v1(self.source)

    def test_migration_preserve_tickets_champs_identifiants_et_inconnues(self):
        empreinte = sha256(self.source.read_bytes()).hexdigest()
        rapport = migration.migrer_vers_copie(self.source, self.destination, self.sauvegarde)
        self.assertEqual((rapport.version, rapport.appliquee, rapport.integrite), (2, True, "ok"))
        self.assertEqual((rapport.total_tickets, rapport.total_importes, rapport.violations_cles_etrangeres), (2, 2, 0))
        self.assertEqual(sha256(self.source.read_bytes()).hexdigest(), empreinte)
        with closing(ouvrir_sqlite(self.source, lecture_seule=True)) as avant, closing(ouvrir_sqlite(self.destination, lecture_seule=True)) as apres:
            self.assertEqual(avant.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(avant.execute(migration._LECTURE_V1).fetchall(), apres.execute(migration._LECTURE_V1).fetchall())
            self.assertEqual(apres.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        repo = BaseTicketsV2(self.destination)
        historique = repo.consulter_ticket(3)
        self.assertEqual(historique["provenance"], "historique")
        self.assertIsNone(historique["description_confirmee"])
        self.assertIsNone(historique["modalite"])
        donnees = repo.historique_ticket(3)
        self.assertEqual(donnees["analyses"], [])
        self.assertEqual(donnees["validations"], [])
        self.assertEqual([e["evenement"] for e in donnees["evenements"]], ["importe_v1"])
        self.assertGreater(repo.creer_ticket(TEXTE, modalite="texte", confirmation_utilisateur=True), 17)

    def test_idempotence_et_restauration_vers_un_nouveau_fichier(self):
        migration.migrer_vers_copie(self.source, self.destination, self.sauvegarde)
        contenu_v2 = self.destination.read_bytes()
        rapport = migration.migrer_vers_copie(self.source, self.destination, self.sauvegarde)
        self.assertFalse(rapport.appliquee)
        self.assertEqual(self.destination.read_bytes(), contenu_v2)
        restauree = self.dossier / "restauration.db"
        migration.sauvegarder_base(self.sauvegarde, restauree)
        with closing(ouvrir_sqlite(restauree, lecture_seule=True)) as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual([r[0] for r in c.execute(migration._LECTURE_V1)], [3, 17])

    def test_rollback_apres_ddl_et_ajout_des_evenements(self):
        invalide = self.dossier / "invalide.sql"
        invalide.write_text(migration.SCHEMA_002.read_text(encoding="utf-8") + "\nINSERT INTO table_absente VALUES (1);", encoding="utf-8")
        with patch.object(migration, "SCHEMA_002", invalide), self.assertRaises(sqlite3.OperationalError):
            migration.migrer_vers_copie(self.source, self.destination, self.sauvegarde)
        with closing(ouvrir_sqlite(self.destination, lecture_seule=True)) as c, closing(ouvrir_sqlite(self.source, lecture_seule=True)) as original:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(c.execute(migration._LECTURE_V1).fetchall(), original.execute(migration._LECTURE_V1).fetchall())
            self.assertEqual([r[0] for r in c.execute("SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name")], ["sqlite_sequence", "tickets"])

    def test_protection_des_fichiers_existants_et_de_la_source(self):
        with self.assertRaises(ValueError):
            migration.migrer_vers_copie(self.source, self.source, self.sauvegarde)
        with self.assertRaises(ValueError):
            BaseTicketsV2(self.source).creer_ticket(TEXTE, modalite="texte", confirmation_utilisateur=True)
        _historique_v1(self.destination)
        contenu = self.destination.read_bytes()
        with self.assertRaises(ValueError):
            migration.migrer_vers_copie(self.source, self.destination, self.sauvegarde)
        self.assertEqual(self.destination.read_bytes(), contenu)


class TestCycleDeVieSQLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyse = MoteurHybride().analyser(TEXTE, impact="fort", urgence="moyenne")

    def setUp(self):
        dossier = Path(self.enterContext(TemporaryDirectory()))
        source = dossier / "initiale.db"
        self.chemin = dossier / "v2.db"
        _historique_v1(source)
        migration.migrer_vers_copie(source, self.chemin, dossier / "avant.db")
        self.repo = BaseTicketsV2(self.chemin)
        self.id = self.repo.creer_ticket(TEXTE, modalite="image", statut_extraction="rejetee", confirmation_utilisateur=True)

    def test_ticket_confirme_et_minimisation(self):
        with self.assertRaises(ValueError):
            self.repo.creer_ticket(TEXTE, modalite="audio")
        cle_fictive = "gsk_ValeurFictivePourUnTestUnitaire"
        identifiant = self.repo.creer_ticket(
            f"{TEXTE}\nContact fictif alice@example.invalid. Valeur {cle_fictive}", modalite="audio", confirmation_utilisateur=True,
        )
        ticket = self.repo.consulter_ticket(identifiant)
        self.assertEqual((ticket["modalite"], ticket["statut"]), ("audio", "Nouveau"))
        self.assertTrue(ticket["confirme_le"].endswith("Z"))
        self.assertTrue(ticket["description_confirmee"].startswith(TEXTE))
        self.assertNotIn(cle_fictive, ticket["texte"])
        self.assertNotIn("alice@example.invalid", ticket["texte"])
        self.assertEqual(self.repo.consulter_ticket(self.id)["statut_extraction"], "rejetee")

    def test_analyses_sources_et_decisions_successives_en_ajout(self):
        premier = self.repo.enregistrer_analyse(self.id, self.analyse)
        gemini = ClassificationGemini(StatutGemini.PROPOSITION, "Réseau et VPN", "Messagerie")
        alternative = replace(self.analyse, classification=replace(self.analyse.classification, confiance_ml=0.79), proposition_gemini=gemini)
        second = self.repo.enregistrer_analyse(self.id, alternative)
        self.repo.enregistrer_validation(self.id, technicien="tech-01", categorie="Logiciels et applications", priorite="Moyenne",
                                         justification="Décision de test après examen du ticket.", analyse_id=premier)
        self.repo.enregistrer_validation(self.id, technicien="tech-02", categorie="Réseau et VPN",
                                         justification="Le tunnel est concerné par l'incident.", analyse_id=second)
        self.repo.enregistrer_validation(self.id, technicien="tech-02", priorite="Haute",
                                         justification="Impact confirmé dans ce scénario fictif.", analyse_id=second)
        ticket = self.repo.consulter_ticket(self.id)
        self.assertEqual((ticket["categorie"], ticket["priorite"], ticket["derniere_analyse_id"]), ("Réseau et VPN", "Haute", second))
        h = self.repo.historique_ticket(self.id)
        self.assertEqual([a["id"] for a in h["analyses"]], [premier, second])
        self.assertEqual(h["analyses"][0]["confiance_ml"], self.analyse.classification.confiance_ml)
        self.assertEqual(h["analyses"][0]["version_modele_ml"], "v2-exp-001")
        self.assertEqual(h["analyses"][1]["categorie_gemini"], "Messagerie")
        self.assertEqual(h["analyses"][1]["statut_gemini"], "proposition")
        self.assertEqual(h["analyses"][1]["seuil_ml"], self.analyse.classification.seuil_utilise)
        self.assertEqual(h["validations"][0]["categorie"], "Logiciels et applications")
        self.assertEqual(h["validations"][0]["priorite"], "Moyenne")
        self.assertEqual([s["kb_id"] for s in h["sources_rag"]], ["NET-01", "NET-01"])
        self.assertEqual(h["sources_rag"][0]["score"], self.analyse.recherche_rag.fiches[0].score)
        self.assertEqual(h["sources_rag"][0]["version"], self.analyse.recherche_rag.fiches[0].fiche.version)
        stats = self.repo.indicateurs()
        self.assertEqual(stats["nombre_confiances_ml"], 1)
        self.assertEqual(stats["confiance_ml_moyenne"], 0.79)

    def test_cles_etrangeres_et_rollback_des_sources(self):
        source = self.analyse.recherche_rag.fiches[0]
        double = replace(self.analyse, recherche_rag=replace(self.analyse.recherche_rag, fiches=(source, source)))
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.enregistrer_analyse(self.id, double)
        h = self.repo.historique_ticket(self.id)
        self.assertEqual((h["analyses"], h["sources_rag"]), ([], []))
        self.assertEqual([e["evenement"] for e in h["evenements"]], ["cree"])

        analyse_id = self.repo.enregistrer_analyse(self.id, self.analyse)
        autre_id = self.repo.creer_ticket(TEXTE, modalite="texte", confirmation_utilisateur=True)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.enregistrer_validation(autre_id, categorie="Matériel", technicien="tech-01",
                                             justification="Tentative sur un ticket distinct.", analyse_id=analyse_id)
        self.assertIsNone(self.repo.consulter_ticket(autre_id)["categorie"])
        with closing(ouvrir_sqlite(self.chemin)) as c:
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute("UPDATE analyses_ia SET confiance_ml = ? WHERE id = ?", (0.1, analyse_id))
            self.assertIsNone(c.execute("PRAGMA foreign_key_check").fetchone())

    def test_validation_v2_sur_ticket_historique_conserve_les_valeurs_v1(self):
        self.repo.enregistrer_validation(3, technicien="tech-01", categorie="Réseau et VPN", priorite="Haute",
                                         reponse_finale="Nouvelle réponse fictive.", justification="Correction de test.")
        ticket = self.repo.consulter_ticket(3)
        self.assertEqual((ticket["categorie"], ticket["priorite"], ticket["reponse_finale"]),
                         ("Réseau et VPN", "Haute", "Nouvelle réponse fictive."))
        with closing(ouvrir_sqlite(self.chemin, lecture_seule=True)) as c:
            self.assertEqual(tuple(c.execute("SELECT categorie, priorite, reponse_finale FROM tickets WHERE id = 3").fetchone()),
                             ("Messagerie", "Moyenne", "Réponse historique fictive."))
        self.assertEqual(self.repo.indicateurs()["par_categorie_validee_v2"], {"Réseau et VPN": 1})

    def test_ajout_de_sources_et_purge_en_cascade(self):
        analyse_id = self.repo.enregistrer_analyse(self.id, self.analyse)
        source = self.analyse.recherche_rag.fiches[0]
        supplement = replace(source, fiche=replace(source.fiche, kb_id="NET-TEST"))
        self.assertEqual(self.repo.enregistrer_sources_rag(analyse_id, [supplement]), 1)
        self.assertEqual([r["rang"] for r in self.repo.historique_ticket(self.id)["sources_rag"]], [1, 2])
        self.repo.enregistrer_validation(self.id, technicien="tech-01", priorite="Haute",
                                         justification="Décision de test.", analyse_id=analyse_id)
        self.assertTrue(self.repo.supprimer_ticket(self.id))
        self.assertFalse(self.repo.supprimer_ticket(self.id))
        self.assertIsNone(self.repo.consulter_ticket(self.id))
        with closing(ouvrir_sqlite(self.chemin, lecture_seule=True)) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM analyses_ia").fetchone()[0], 0)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM sources_rag").fetchone()[0], 0)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM validations_humaines").fetchone()[0], 0)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM historique_evenements WHERE ticket_id = ?", (self.id,)).fetchone()[0], 0)

    def test_statuts_historique_et_indicateurs(self):
        self.assertTrue(self.repo.changer_statut(self.id, "En cours", technicien="tech-01", motif="Prise en charge."))
        self.assertFalse(self.repo.changer_statut(self.id, "En cours", technicien="tech-01", motif="Déjà pris en charge."))
        self.repo.enregistrer_validation(self.id, technicien="tech-01", categorie="Réseau et VPN", priorite="Haute",
                                         justification="Validation fictive de la catégorie et de la priorité.")
        self.assertTrue(self.repo.changer_statut(self.id, "Résolu", technicien="tech-01", motif="Vérification terminée."))
        with self.assertRaises(ValueError):
            self.repo.changer_statut(self.id, "invalide", technicien="tech-01", motif="Cas invalide.")
        h = self.repo.historique_ticket(self.id)["evenements"]
        self.assertEqual([e["evenement"] for e in h], ["cree", "statut_modifie", "decision_humaine", "statut_modifie"])
        self.assertEqual((h[-1]["statut_avant"], h[-1]["statut_apres"]), ("En cours", "Résolu"))
        stats = self.repo.indicateurs()
        self.assertEqual((stats["total"], stats["resolus"], stats["historiques"]), (3, 2, 2))
        self.assertEqual(stats["par_statut"], {"Nouveau": 1, "Résolu": 2})
        self.assertEqual(stats["par_modalite"], {None: 2, "image": 1})
        self.assertEqual(stats["par_categorie_validee_v2"], {"Réseau et VPN": 1})
        self.assertEqual(stats["par_priorite_validee_v2"], {"Haute": 1})
        self.assertEqual((stats["nouveaux"], stats["nombre_confiances_ml"], stats["confiance_ml_moyenne"]), (1, 0, None))
        self.assertEqual(self.repo.lister_tickets()[0]["id"], self.id)

    def test_repartition_du_dossier_distingue_prediction_validation_et_historique(self):
        analyse_id = self.repo.enregistrer_analyse(self.id, self.analyse)
        ml = self.analyse.classification.categorie_ml
        metier = self.analyse.classification.priorite_metier
        stats = self.repo.indicateurs()
        self.assertCountEqual(stats["repartition_categorie_dossier"], [
            (ml, "proposee", 1), ("Messagerie", "historique", 1), (None, "manquante", 1),
        ])
        self.assertCountEqual(stats["repartition_priorite_dossier"], [
            (metier, "proposee", 1), ("Moyenne", "historique", 1), (None, "manquante", 1),
        ])
        self.assertEqual(stats["par_categorie_validee_v2"], {})
        self.assertEqual(stats["par_priorite_validee_v2"], {})

        self.repo.enregistrer_validation(self.id, technicien="tech-test", categorie="Matériel", priorite="Basse",
                                         justification="Correction de test documentée.", analyse_id=analyse_id)
        stats = self.repo.indicateurs()
        self.assertIn(("Matériel", "validee", 1), stats["repartition_categorie_dossier"])
        self.assertIn(("Basse", "validee", 1), stats["repartition_priorite_dossier"])
        self.assertNotIn((ml, "proposee", 1), stats["repartition_categorie_dossier"])
        self.assertEqual(stats["par_categorie_predite"], {ml: 1, None: 2})
        self.assertEqual(stats["par_priorite_metier"], {metier: 1, None: 2})
