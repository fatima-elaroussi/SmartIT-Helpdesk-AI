"""Accès V2 à SQLite, indépendant du module historique appelé par Streamlit."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
import re
import unicodedata
import sqlite3
import json

from .compte_rendu import preparer
from typing import TYPE_CHECKING

from .configuration import CATEGORIES
from .priorite import PRIORITES
from .securite import proteger_texte

if TYPE_CHECKING:
    from .assistance_hybride import AnalyseHybride
    from .similarite import FichePertinente


VERSION_SCHEMA = 2
STATUTS = ("Nouveau", "En cours", "Résolu")
MODALITES = ("texte", "audio", "image")
_IDENTIFIANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def ouvrir_sqlite(chemin: Path, *, lecture_seule: bool = False) -> sqlite3.Connection:
    mode = "ro" if lecture_seule else "rw"
    connexion = sqlite3.connect(chemin.resolve().as_uri() + f"?mode={mode}", uri=True, autocommit=True)
    try:
        connexion.execute("PRAGMA foreign_keys = ON")
        if connexion.execute("PRAGMA foreign_keys").fetchone() != (1,):
            raise RuntimeError("SQLite n'applique pas les clés étrangères.")
        connexion.row_factory = sqlite3.Row
        return connexion
    except BaseException:
        connexion.close()
        raise


@contextmanager
def transaction(connexion: sqlite3.Connection) -> Iterator[None]:
    connexion.execute("BEGIN IMMEDIATE")
    try:
        yield
        connexion.execute("COMMIT")
    except BaseException:
        if connexion.in_transaction:
            connexion.execute("ROLLBACK")
        raise


def _identifiant(valeur: str, libelle: str) -> str:
    if not isinstance(valeur, str) or not _IDENTIFIANT.fullmatch(valeur):
        raise ValueError(f"Identifiant {libelle} invalide.")
    if proteger_texte(f"Identifiant local.\n{valeur}").texte != f"Identifiant local.\n{valeur}":
        raise ValueError(f"Identifiant {libelle} incompatible avec la protection des données.")
    return valeur


def _alias_technicien(valeur: str) -> str:
    alias = unicodedata.normalize("NFKC", valeur.strip()) if isinstance(valeur, str) else ""
    alias = re.sub(" +", " ", alias)
    if not alias:
        raise ValueError("Renseignez le nom du technicien dans ce formulaire.")
    if not re.fullmatch(r"[^\W_][\w .’'-]{0,63}", alias):
        raise ValueError("Nom du technicien invalide. Commencez par une lettre ou un chiffre et utilisez au maximum "
                         "64 caractères (lettres, chiffres, espaces, points, apostrophes, tirets ou _).")
    texte = f"Identifiant local.\n{alias}"
    if proteger_texte(texte).texte != texte:
        raise ValueError("Utilisez un nom de technicien sans donnée sensible.")
    return alias


def _texte_minimise(texte: str, limite: int, libelle: str) -> str:
    if not isinstance(texte, str) or not 0 < len(texte.strip()) <= limite:
        raise ValueError(f"{libelle} doit contenir entre 1 et {limite} caractères.")
    protege = proteger_texte(texte.strip())
    if protege.texte is None:
        raise ValueError(f"{libelle} doit être revu avant conservation.")
    return protege.texte


def _enum_optionnelle(valeur: str | None, valeurs: tuple[str, ...]) -> str | None:
    if not isinstance(valeur, str):
        return None
    normalisee = valeur.strip().casefold()
    return next((v for v in valeurs if v.casefold() == normalisee), None)


def _ticket(connexion: sqlite3.Connection, ticket_id: int) -> sqlite3.Row:
    ligne = connexion.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    if ligne is None:
        raise LookupError("Ticket introuvable.")
    return ligne


def _evenement(
    connexion: sqlite3.Connection, ticket_id: int, evenement: str, *, analyse_id: int | None = None,
    validation_id: int | None = None, acteur: str | None = None, statut_avant: str | None = None,
    statut_apres: str | None = None, motif: str | None = None,
) -> None:
    connexion.execute(
        """INSERT INTO historique_evenements
           (ticket_id, evenement, analyse_id, validation_id, acteur, statut_avant, statut_apres, motif)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (ticket_id, evenement, analyse_id, validation_id, acteur, statut_avant, statut_apres, motif),
    )


_CONSULTATION = """
    SELECT t.id, t.date, t.texte, t.confiance, t.statut, t.assistance_json,
           COALESCE(vc.categorie, t.categorie) AS categorie,
           COALESCE(vp.priorite, t.priorite) AS priorite,
           COALESCE(vr.reponse_finale, t.reponse_finale) AS reponse_finale,
           NULLIF(TRIM(t.categorie), '') AS categorie_historique,
           NULLIF(TRIM(t.priorite), '') AS priorite_historique,
           vc.categorie AS categorie_validee, vp.priorite AS priorite_validee,
           t.modalite, t.confirme_le, t.statut_extraction,
           CASE WHEN t.confirme_le IS NOT NULL THEN t.texte END AS description_confirmee,
           CASE WHEN t.confirme_le IS NULL THEN 'historique' ELSE 'v2' END AS provenance,
           a.id AS derniere_analyse_id, a.categorie_ml, a.confiance_ml, a.priorite_metier
    FROM tickets AS t
    LEFT JOIN analyses_ia AS a ON a.id = (
        SELECT id FROM analyses_ia WHERE ticket_id = t.id ORDER BY id DESC LIMIT 1
    )
    LEFT JOIN validations_humaines AS vc ON vc.id = (
        SELECT id FROM validations_humaines WHERE ticket_id = t.id AND categorie IS NOT NULL ORDER BY id DESC LIMIT 1
    )
    LEFT JOIN validations_humaines AS vp ON vp.id = (
        SELECT id FROM validations_humaines WHERE ticket_id = t.id AND priorite IS NOT NULL ORDER BY id DESC LIMIT 1
    )
    LEFT JOIN validations_humaines AS vr ON vr.id = (
        SELECT id FROM validations_humaines WHERE ticket_id = t.id AND reponse_finale IS NOT NULL ORDER BY id DESC LIMIT 1
    )
"""


def _repartition_dossier(connexion: sqlite3.Connection, champs: tuple[str, str, str]) -> list[tuple]:
    valide, historique, propose = champs
    return [tuple(ligne) for ligne in connexion.execute(f"""
        SELECT COALESCE({valide}, {historique}, {propose}) AS valeur,
               CASE WHEN {valide} IS NOT NULL THEN 'validee'
                    WHEN {historique} IS NOT NULL THEN 'historique'
                    WHEN {propose} IS NOT NULL THEN 'proposee'
                    ELSE 'manquante' END AS origine,
               COUNT(*)
        FROM ({_CONSULTATION}) GROUP BY valeur, origine
    """)]


class BaseTicketsV2:
    def __init__(self, chemin: str | Path) -> None:
        self.chemin = Path(chemin)

    @contextmanager
    def _connexion(self, *, ecriture: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(ouvrir_sqlite(self.chemin, lecture_seule=not ecriture)) as connexion:
            if connexion.execute("PRAGMA user_version").fetchone()[0] != VERSION_SCHEMA:
                raise ValueError("Cette opération requiert une base SQLite migrée en V2.")
            with (transaction(connexion) if ecriture else nullcontext()):
                yield connexion

    def creer_ticket(
        self, description_confirmee: str, *, modalite: str, confirmation_utilisateur: bool = False,
        statut_extraction: str | None = None,
    ) -> int:
        texte = self._description_ticket(description_confirmee, modalite, confirmation_utilisateur, statut_extraction)
        with self._connexion(ecriture=True) as c:
            return self._inserer_ticket(c, texte, modalite, statut_extraction)

    @staticmethod
    def _description_ticket(description: str, modalite: str, confirmation: bool, statut_extraction: str | None) -> str:
        if confirmation is not True:
            raise ValueError("La description doit être confirmée avant enregistrement.")
        if modalite not in MODALITES or statut_extraction not in (None, "acceptee", "rejetee"):
            raise ValueError("Modalité ou statut d'extraction invalide.")
        if modalite == "texte" and statut_extraction is not None:
            raise ValueError("La saisie texte ne comporte pas d'extraction multimodale.")
        return _texte_minimise(description, 4000, "La description")

    @staticmethod
    def _inserer_ticket(
        c: sqlite3.Connection, texte: str, modalite: str, statut_extraction: str | None, cle_creation: str | None = None,
    ) -> int:
        identifiant = c.execute(
            """INSERT INTO tickets (date, texte, modalite, confirme_le, statut_extraction, cle_creation)
               VALUES (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), ?, ?,
                       strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), ?, ?)""",
            (texte, modalite, statut_extraction, cle_creation),
        ).lastrowid
        _evenement(c, identifiant, "cree", statut_apres="Nouveau")
        return identifiant

    def creer_ticket_avec_analyse(
        self, description_confirmee: str, analyse: AnalyseHybride, *, modalite: str, cle_creation: str,
        confirmation_utilisateur: bool = False, statut_extraction: str | None = None,
        reponses_gemini: int | None = None,
    ) -> int:
        """Enregistre le ticket, son analyse et ses sources dans une seule transaction."""
        if not isinstance(cle_creation, str) or not re.fullmatch(r"[a-f0-9]{32}", cle_creation):
            raise ValueError("Clé de soumission invalide.")
        texte = self._description_ticket(description_confirmee, modalite, confirmation_utilisateur, statut_extraction)
        with self._connexion(ecriture=True) as c:
            precedent = c.execute(
                "SELECT id, texte, modalite, statut_extraction FROM tickets WHERE cle_creation = ?", (cle_creation,),
            ).fetchone()
            if precedent is not None:
                if tuple(precedent)[1:] != (texte, modalite, statut_extraction):
                    raise ValueError("Cette soumission correspond à un autre ticket.")
                return precedent["id"]
            ticket_id = self._inserer_ticket(c, texte, modalite, statut_extraction, cle_creation)
            self._inserer_analyse(c, ticket_id, analyse, reponses_gemini)
            c.execute("UPDATE tickets SET assistance_json = ? WHERE id = ?",
                      (json.dumps(preparer(texte, analyse), ensure_ascii=False), ticket_id))
            return ticket_id

    def consulter_ticket(self, ticket_id: int) -> dict | None:
        with self._connexion() as c:
            ligne = c.execute(_CONSULTATION + " WHERE t.id = ?", (ticket_id,)).fetchone()
            return dict(ligne) if ligne is not None else None

    def lister_tickets(self) -> list[dict]:
        with self._connexion() as c:
            return [dict(r) for r in c.execute(_CONSULTATION + """
                ORDER BY CASE COALESCE(vp.priorite, t.priorite, a.priorite_metier)
                  WHEN 'Haute' THEN 1 WHEN 'Moyenne' THEN 2 WHEN 'Basse' THEN 3 ELSE 4 END, t.id DESC
            """)]

    def enregistrer_analyse(self, ticket_id: int, analyse: AnalyseHybride) -> int:
        with self._connexion(ecriture=True) as c:
            _ticket(c, ticket_id)
            return self._inserer_analyse(c, ticket_id, analyse, None)

    def _inserer_analyse(
        self, c: sqlite3.Connection, ticket_id: int, analyse: AnalyseHybride, reponses_gemini: int | None,
    ) -> int:
        if reponses_gemini is not None and (type(reponses_gemini) is not int or reponses_gemini < 0):
            raise ValueError("Le nombre de réponses Gemini doit être un entier positif ou nul.")
        classification = analyse.classification
        gemini = analyse.proposition_gemini
        assistance = analyse.assistance_proposee
        version = classification.version_modele
        if version is not None:
            version = _identifiant(version, "de version ML")
        valeurs = (
            ticket_id, version, _enum_optionnelle(classification.categorie_ml, CATEGORIES),
            classification.confiance_ml, classification.seuil_utilise, analyse.routage_initial.value,
            classification.decision_routage.value, _enum_optionnelle(classification.categorie_proposee, CATEGORIES),
            _enum_optionnelle(gemini.categorie, CATEGORIES) if gemini else None,
            gemini.statut.value if gemini else None, assistance.statut.value, reponses_gemini, analyse.recherche_rag.etat.value,
            _enum_optionnelle(classification.impact, ("faible", "modéré", "fort")),
            _enum_optionnelle(classification.urgence, ("faible", "moyenne", "haute")),
            _enum_optionnelle(classification.priorite_ml, PRIORITES), classification.priorite_metier,
        )
        analyse_id = c.execute(
            """INSERT INTO analyses_ia (ticket_id, version_modele_ml, categorie_ml, confiance_ml,
               seuil_ml, routage_initial, decision_routage, categorie_proposee, categorie_gemini,
               statut_gemini, statut_assistance, reponses_gemini, etat_rag, impact, urgence, priorite_ml, priorite_metier)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            valeurs,
        ).lastrowid
        _evenement(c, ticket_id, "analyse_enregistree", analyse_id=analyse_id)
        utilisees = {source.kb_id for source in assistance.sources_utilisees}
        self._inserer_sources(c, analyse_id, ticket_id, analyse.recherche_rag.fiches, utilisees)
        return analyse_id

    @staticmethod
    def _inserer_sources(
        c: sqlite3.Connection, analyse_id: int, ticket_id: int,
        fiches: Iterable[FichePertinente], utilisees: set[str],
    ) -> int:
        rang = c.execute("SELECT COALESCE(MAX(rang), 0) FROM sources_rag WHERE analyse_id = ?", (analyse_id,)).fetchone()[0]
        lignes = [
            (analyse_id, num, _identifiant(p.fiche.kb_id, "de fiche"),
             _identifiant(p.fiche.version, "de version de fiche"), p.score, int(p.fiche.kb_id in utilisees))
            for num, p in enumerate(fiches, rang + 1)
        ]
        if lignes:
            c.executemany("INSERT INTO sources_rag VALUES (?, ?, ?, ?, ?, ?)", lignes)
            _evenement(c, ticket_id, "sources_enregistrees", analyse_id=analyse_id)
        return len(lignes)

    def enregistrer_sources_rag(self, analyse_id: int, fiches: Iterable[FichePertinente]) -> int:
        """Ajoute des références liées à une analyse existante, sans écraser les rangs acquis."""
        with self._connexion(ecriture=True) as c:
            analyse = c.execute("SELECT ticket_id FROM analyses_ia WHERE id = ?", (analyse_id,)).fetchone()
            if analyse is None:
                raise LookupError("Analyse introuvable.")
            return self._inserer_sources(c, analyse_id, analyse["ticket_id"], fiches, set())

    def enregistrer_validation(
        self, ticket_id: int, *, technicien: str, justification: str,
        categorie: str | None = None, priorite: str | None = None,
        reponse_finale: str | None = None, analyse_id: int | None = None,
        resoudre: bool = False,
    ) -> int:
        if categorie is not None and categorie not in CATEGORIES:
            raise ValueError("Catégorie SmartIT inconnue.")
        if priorite is not None and priorite not in PRIORITES:
            raise ValueError("Priorité SmartIT inconnue.")
        if categorie is None and priorite is None and reponse_finale is None:
            raise ValueError("Renseigner au moins une décision.")
        if resoudre and (categorie is None or priorite is None):
            raise ValueError("Confirmer la catégorie et la priorité avant de résoudre le ticket.")
        acteur = _alias_technicien(technicien)
        motif = _texte_minimise(justification, 1500, "La justification")
        if reponse_finale is not None:
            reponse_finale = _texte_minimise(reponse_finale, 4000, "La réponse finale")
        with self._connexion(ecriture=True) as c:
            precedent = _ticket(c, ticket_id)["statut"]
            decision_id = c.execute(
                """INSERT INTO validations_humaines
                   (ticket_id, analyse_id, technicien, categorie, priorite, justification, reponse_finale)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (ticket_id, analyse_id, acteur, categorie, priorite, motif, reponse_finale),
            ).lastrowid
            _evenement(c, ticket_id, "decision_humaine", analyse_id=analyse_id, validation_id=decision_id, acteur=acteur)
            if resoudre and precedent != "Résolu":
                c.execute("UPDATE tickets SET statut = ? WHERE id = ?", ("Résolu", ticket_id))
                _evenement(c, ticket_id, "statut_modifie", acteur=acteur, statut_avant=precedent,
                           statut_apres="Résolu", motif=motif, validation_id=decision_id)
            return decision_id

    def changer_statut(self, ticket_id: int, statut: str, *, technicien: str, motif: str | None = None) -> bool:
        if statut not in STATUTS:
            raise ValueError("Statut de ticket inconnu.")
        acteur = _alias_technicien(technicien)
        motif = _texte_minimise(motif, 1500, "Le motif") if motif and motif.strip() else None
        with self._connexion(ecriture=True) as c:
            precedent = _ticket(c, ticket_id)["statut"]
            if precedent == statut:
                return False
            c.execute("UPDATE tickets SET statut = ? WHERE id = ?", (statut, ticket_id))
            _evenement(c, ticket_id, "statut_modifie", acteur=acteur, statut_avant=precedent, statut_apres=statut, motif=motif)
            return True

    def historique_ticket(self, ticket_id: int) -> dict:
        with self._connexion() as c, transaction_lecture(c):
            _ticket(c, ticket_id)
            return {
                "analyses": [dict(r) for r in c.execute("SELECT * FROM analyses_ia WHERE ticket_id = ? ORDER BY id", (ticket_id,))],
                "sources_rag": [dict(r) for r in c.execute(
                    """SELECT s.* FROM sources_rag s JOIN analyses_ia a ON a.id = s.analyse_id
                       WHERE a.ticket_id = ? ORDER BY s.analyse_id, s.rang""", (ticket_id,),
                )],
                "validations": [dict(r) for r in c.execute("SELECT * FROM validations_humaines WHERE ticket_id = ? ORDER BY id", (ticket_id,))],
                "evenements": [dict(r) for r in c.execute("SELECT * FROM historique_evenements WHERE ticket_id = ? ORDER BY id", (ticket_id,))],
            }

    def indicateurs(self) -> dict:
        with self._connexion() as c, transaction_lecture(c):
            total, nouveaux, resolus, historiques = c.execute(
                """SELECT COUNT(*), COUNT(CASE WHEN statut = 'Nouveau' THEN 1 END),
                          COUNT(CASE WHEN statut = 'Résolu' THEN 1 END), COUNT(*) - COUNT(confirme_le)
                   FROM tickets"""
            ).fetchone()
            nombre_confiances, confiance_moyenne = c.execute(
                """SELECT COUNT(confiance_ml), AVG(confiance_ml) FROM analyses_ia
                   WHERE id IN (SELECT MAX(id) FROM analyses_ia GROUP BY ticket_id)"""
            ).fetchone()
            mesures_gemini, recours = c.execute(
                "SELECT COUNT(reponses_gemini), COUNT(CASE WHEN reponses_gemini > 0 THEN 1 END) FROM analyses_ia"
            ).fetchone()
            avis_comparables, desaccords = c.execute(
                """SELECT COUNT(*), COUNT(CASE WHEN categorie_ml <> categorie_gemini THEN 1 END)
                   FROM analyses_ia WHERE categorie_ml IS NOT NULL AND categorie_gemini IS NOT NULL"""
            ).fetchone()
            tickets_comparables, corrections = c.execute("""
                SELECT COUNT(*), COALESCE(SUM(corrige), 0) FROM (
                    SELECT v.ticket_id, MAX(CASE WHEN v.categorie <> a.categorie_ml
                                                  OR (a.priorite_metier <> 'À vérifier' AND v.priorite <> a.priorite_metier)
                                             THEN 1 ELSE 0 END) AS corrige
                    FROM validations_humaines v JOIN analyses_ia a ON v.analyse_id = a.id
                    WHERE (v.categorie IS NOT NULL AND a.categorie_ml IS NOT NULL)
                       OR (v.priorite IS NOT NULL AND a.priorite_metier <> 'À vérifier')
                    GROUP BY v.ticket_id
                )
            """).fetchone()
            return {
                "total": total, "nouveaux": nouveaux, "resolus": resolus, "historiques": historiques,
                "nombre_confiances_ml": nombre_confiances, "confiance_ml_moyenne": confiance_moyenne,
                "total_analyses": c.execute("SELECT COUNT(*) FROM analyses_ia").fetchone()[0],
                "analyses_recours_mesure": mesures_gemini, "analyses_recours_gemini": recours,
                "avis_comparables": avis_comparables, "desaccords": desaccords,
                "tickets_correction_comparable": tickets_comparables, "tickets_corriges": corrections,
                "par_categorie": dict(c.execute(f"SELECT categorie, COUNT(*) FROM ({_CONSULTATION}) GROUP BY categorie")),
                "par_priorite": dict(c.execute(f"SELECT priorite, COUNT(*) FROM ({_CONSULTATION}) GROUP BY priorite")),
                "repartition_categorie_dossier": _repartition_dossier(
                    c, ("categorie_validee", "categorie_historique", "categorie_ml")
                ),
                "repartition_priorite_dossier": _repartition_dossier(
                    c, ("priorite_validee", "priorite_historique", "priorite_metier")
                ),
                "par_categorie_predite": dict(c.execute(
                    f"SELECT categorie_ml, COUNT(*) FROM ({_CONSULTATION}) GROUP BY categorie_ml"
                )),
                "par_priorite_metier": dict(c.execute(
                    f"SELECT priorite_metier, COUNT(*) FROM ({_CONSULTATION}) GROUP BY priorite_metier"
                )),
                "par_jour": dict(c.execute("SELECT date(date), COUNT(*) FROM tickets GROUP BY date(date) ORDER BY date(date)")),
                "par_statut": dict(c.execute("SELECT statut, COUNT(*) FROM tickets GROUP BY statut")),
                "par_modalite": dict(c.execute("SELECT modalite, COUNT(*) FROM tickets GROUP BY modalite")),
                "par_categorie_validee_v2": dict(c.execute(
                    """SELECT categorie, COUNT(*) FROM validations_humaines
                       WHERE id IN (SELECT MAX(id) FROM validations_humaines WHERE categorie IS NOT NULL GROUP BY ticket_id)
                       GROUP BY categorie"""
                )),
                "par_priorite_validee_v2": dict(c.execute(
                    """SELECT priorite, COUNT(*) FROM validations_humaines
                       WHERE id IN (SELECT MAX(id) FROM validations_humaines WHERE priorite IS NOT NULL GROUP BY ticket_id)
                       GROUP BY priorite"""
                )),
            }

    def supprimer_ticket(self, ticket_id: int) -> bool:
        """Purge explicite d'un ticket et de ses données dépendantes par cascade."""
        with self._connexion(ecriture=True) as c:
            return c.execute("DELETE FROM tickets WHERE id = ?", (ticket_id,)).rowcount == 1


@contextmanager
def transaction_lecture(connexion: sqlite3.Connection) -> Iterator[None]:
    """Obtient un instantané cohérent pour les lectures sur plusieurs tables."""
    connexion.execute("BEGIN")
    try:
        yield
    finally:
        connexion.execute("ROLLBACK")
