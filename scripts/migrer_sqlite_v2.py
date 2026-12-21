"""Crée une sauvegarde SQLite et applique le schéma 002 à une copie distincte."""

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3

from modules.base_v2 import VERSION_SCHEMA, ouvrir_sqlite, transaction
from modules.configuration import RACINE_PROJET


SCHEMA_002 = RACINE_PROJET / "migrations/002_sqlite.sql"
_COLONNES_V1 = ("id", "date", "texte", "categorie", "priorite", "confiance", "statut", "assistance_json", "reponse_finale")
_LECTURE_V1 = "SELECT id, date, texte, categorie, priorite, confiance, statut, assistance_json, reponse_finale FROM tickets ORDER BY id"


@dataclass(frozen=True)
class RapportMigration:
    appliquee: bool
    version: int
    total_tickets: int
    total_importes: int
    integrite: str = "ok"
    violations_cles_etrangeres: int = 0


def _distincts(*chemins: Path) -> None:
    for i, chemin in enumerate(chemins):
        for autre in chemins[:i]:
            if chemin.resolve() == autre.resolve() or (chemin.exists() and autre.exists() and chemin.samefile(autre)):
                raise ValueError("Utiliser des chemins distincts pour la source, la sauvegarde et la copie.")


def verifier_integrite(connexion: sqlite3.Connection) -> None:
    if connexion.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Les clés étrangères ne sont pas actives.")
    if [r[0] for r in connexion.execute("PRAGMA integrity_check")] != ["ok"]:
        raise RuntimeError("La vérification d'intégrité SQLite a échoué.")
    if connexion.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RuntimeError("Des relations SQLite sont invalides.")


def sauvegarder_base(source: str | Path, destination: str | Path) -> None:
    """Copie une base cohérente avec l'API backup, sans remplacer de fichier existant."""
    source, cible = Path(source), Path(destination)
    _distincts(source, cible)
    with closing(ouvrir_sqlite(source, lecture_seule=True)) as origine:
        verifier_integrite(origine)
        # La réservation exclusive interdit même un écrasement concurrent du chemin cible.
        with cible.open("xb"):
            pass
        with closing(ouvrir_sqlite(cible)) as copie:
            origine.backup(copie)
            verifier_integrite(copie)


def _rapport(connexion: sqlite3.Connection, *, appliquee: bool) -> RapportMigration:
    version = connexion.execute("PRAGMA user_version").fetchone()[0]
    if version != VERSION_SCHEMA:
        raise ValueError("La destination existe déjà et son schéma n'est pas en V2.")
    verifier_integrite(connexion)
    total = connexion.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    importes = connexion.execute("SELECT COUNT(*) FROM historique_evenements WHERE evenement = 'importe_v1'").fetchone()[0]
    return RapportMigration(appliquee, version, total, importes)


def _appliquer_schema(connexion: sqlite3.Connection) -> RapportMigration:
    """Applique les DDL à la connexion portée par la copie de travail."""
    with transaction(connexion):
        version = connexion.execute("PRAGMA user_version").fetchone()[0]
        if version == VERSION_SCHEMA:
            return _rapport(connexion, appliquee=False)
        if version != 0:
            raise ValueError("Version de schéma source non prise en charge.")
        colonnes = tuple(r[1] for r in connexion.execute("PRAGMA table_info(tickets)"))
        if colonnes != _COLONNES_V1:
            raise ValueError("La structure de la table tickets ne correspond pas au prototype historique.")
        historique = connexion.execute(_LECTURE_V1).fetchall()
        connexion.executescript(SCHEMA_002.read_text(encoding="utf-8"))
        if connexion.execute(_LECTURE_V1).fetchall() != historique:
            raise RuntimeError("La migration a modifié des valeurs historiques.")
        connexion.execute("PRAGMA user_version = 2")
        rapport = _rapport(connexion, appliquee=True)
        if rapport.total_tickets != len(historique) or rapport.total_importes != len(historique):
            raise RuntimeError("Le nombre de tickets importés est incohérent.")
        return rapport


def migrer_vers_copie(
    source: str | Path, destination: str | Path, sauvegarde: str | Path,
) -> RapportMigration:
    """Migre exclusivement une nouvelle copie, ou vérifie la destination déjà migrée."""
    source, destination, sauvegarde = Path(source), Path(destination), Path(sauvegarde)
    _distincts(source, destination, sauvegarde)
    if destination.exists():
        with closing(ouvrir_sqlite(destination, lecture_seule=True)) as copie:
            return _rapport(copie, appliquee=False)
    sauvegarder_base(source, sauvegarde)
    sauvegarder_base(sauvegarde, destination)
    with closing(ouvrir_sqlite(destination)) as copie:
        rapport = _appliquer_schema(copie)
    # Vérifie également la base après fermeture de la transaction et réouverture.
    with closing(ouvrir_sqlite(destination, lecture_seule=True)) as copie:
        return _rapport(copie, appliquee=rapport.appliquee)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--sauvegarde", type=Path, required=True)
    args = parser.parse_args(argv)
    rapport = migrer_vers_copie(args.source, args.destination, args.sauvegarde)
    print(json.dumps(asdict(rapport), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
