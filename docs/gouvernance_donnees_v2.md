# Gouvernance des données SmartIT V2

## Audit de la base utilisée par Streamlit

`tickets.db` a été ouvert en lecture seule avec SQLite 3.45.3. Son `user_version` est `0` et le contrôle d'intégrité a renvoyé `ok`. La base contient une table métier `tickets` et la table interne `sqlite_sequence`. Elle contient un ticket résolu, d'identifiant `1`, sans table liée ni clé étrangère. L'assistance présente est un objet JSON lisible. Le contrôle agrégé des champs texte n'a trouvé aucun motif de clé API reconnu. Ce contrôle ne couvre pas toutes les formes de secrets.

| Champs V1 | Usage observé |
| --- | --- |
| `id`, `date`, `texte` | Identifiant autoincrémenté, date locale du poste, description soumise |
| `categorie`, `priorite`, `confiance` | Catégorie et priorité retenues au dépôt, avec la confiance du modèle de catégorie |
| `statut` | `Nouveau` au dépôt, `Résolu` lors de la validation par le technicien |
| `assistance_json`, `reponse_finale` | Brouillon et assistance générative, puis réponse finale corrigée |

`app.py` importe `ajouter_ticket`, `charger_tous_tickets` et `resoudre_ticket` depuis `modules/base.py`. Le module initialise la table dès son import. Le dépôt insère une ligne, la consultation et le tableau de bord lisent la liste, et la résolution écrase `categorie`, `priorite`, `reponse_finale` et `statut`. La confiance et le JSON d'assistance restent dans leurs colonnes. Le rapprochement entre la confiance ML initiale et une catégorie modifiée ensuite devient donc ambigu. La V1 ne fournit ni suppression dédiée, ni historique de corrections ou d'acteurs, ni horodatage de validation.

Les opérations historiques qui insèrent ou modifient des valeurs utilisent des paramètres SQL. Le schéma accepte des champs métier absents, des statuts arbitraires et des confiances hors plage. Les descriptions, brouillons et réponses sont stockés dans le fichier SQLite sous forme lisible. Le repli historique peut également inclure le texte d'une exception fournisseur dans le JSON. Le code de l'interface inspecté n'établit pas une authentification ou une autorisation distincte pour consulter les tickets. Restreindre l'accès au fichier et aux sauvegardes demeure nécessaire.

## Schéma relationnel V2

```mermaid
erDiagram
    tickets ||--o{ analyses_ia : "analyses successives"
    analyses_ia ||--o{ sources_rag : "fiches de recherche"
    tickets ||--o{ validations_humaines : "décisions successives"
    tickets ||--o{ historique_evenements : "cycle de vie"
    analyses_ia o|--o{ validations_humaines : "analyse examinée"
    analyses_ia o|--o{ historique_evenements : "référence"
    validations_humaines o|--o{ historique_evenements : "référence"
```

| Table | Contenu |
| --- | --- |
| `tickets` | Colonnes V1 conservées, modalité `texte`, `audio` ou `image`, horodatage UTC de confirmation pour les nouveaux tickets, état d'extraction facultatif. Le texte est stocké une seule fois. `description_confirmee` est exposée à partir de `texte` et de `confirme_le`. |
| `analyses_ia` | Instantanés successifs avec catégorie, confiance et version ML, seuil, routage initial et final, proposition de catégorie, avis Gemini et statuts, axes métier et priorités. |
| `sources_rag` | Rang, identifiant, version, similarité cosinus et indication d'utilisation par l'assistance. |
| `validations_humaines` | Décisions successives de catégorie, priorité ou réponse finale, avec alias du technicien, justification, date UTC et analyse examinée si renseignée. |
| `historique_evenements` | Import, création, analyse, ajout des sources, décision humaine et changement de statut. Les événements conservent les liens et, pour les changements de statut, les valeurs avant et après. |

Les décisions partielles conservent leur sens. La catégorie courante provient de la dernière décision qui renseigne une catégorie. La priorité et la réponse finale suivent la même règle indépendamment. Les valeurs historiques servent de projection tant qu'aucune décision V2 ne les remplace dans la consultation. Les validations V2 n'écrasent ni les valeurs V1 ni les prédictions. Les nouvelles tables utilisent des clés étrangères, y compris des liens composés qui empêchent d'associer une validation à l'analyse d'un autre ticket. Des déclencheurs bloquent les `UPDATE` sur les analyses, les sources, les validations et les événements. [Clés étrangères SQLite](https://sqlite.org/foreignkeys.html)

## Migration sur copie et restauration

La migration versionnée `002_sqlite.sql` est additive. Le script ouvre la source en lecture seule, crée une sauvegarde avec `sqlite3.Connection.backup()` et migre une seconde copie. Une transaction couvre la modification du schéma, la création des événements d'import et le passage de `user_version` à `2`. Une erreur déclenche un rollback. Chaque connexion active les clés étrangères. La migration contrôle les neuf colonnes V1, l'identité des valeurs historiques, le nombre de tickets, `integrity_check` et `foreign_key_check`. Le script réouvre la destination pour vérifier l'état effectivement écrit. [API de sauvegarde SQLite](https://sqlite.org/backup.html), [Pragmas de vérification](https://sqlite.org/pragma.html)

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.migrer_sqlite_v2 `
    --source tickets.db `
    --destination "$env:TEMP\smartit_tickets_v2.db" `
    --sauvegarde "$env:TEMP\smartit_avant_v2.db"
```

La source, la destination et la sauvegarde doivent être distinctes. Une relance sur la destination V2 vérifie son intégrité et renvoie `appliquee=false`. Une destination existante d'une autre version est refusée. Si une erreur laisse une copie V1 après rollback, conserver la sauvegarde et choisir de nouveaux chemins pour une nouvelle tentative. La commande ne change pas le fichier utilisé par Streamlit.

Pour restaurer la sauvegarde avant migration dans un fichier distinct, utiliser une cible encore inexistante et la vérifier avant tout branchement de l'application.

```powershell
@'
from contextlib import closing
from os import environ
from pathlib import Path
from modules.base_v2 import ouvrir_sqlite
from scripts.migrer_sqlite_v2 import sauvegarder_base, verifier_integrite

dossier = Path(environ["TEMP"])
restauree = dossier / "smartit_restauree_v1.db"
sauvegarder_base(dossier / "smartit_avant_v2.db", restauree)
with closing(ouvrir_sqlite(restauree, lecture_seule=True)) as base:
    verifier_integrite(base)
    assert base.execute("PRAGMA user_version").fetchone()[0] == 0
    print(base.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
'@ | .\.venv312\Scripts\python.exe -B -X utf8 -
```

La restauration V1 représente l'instantané antérieur à la migration. Les écritures effectuées ultérieurement dans une éventuelle V2 doivent être conservées séparément avant une restauration ou une bascule. Le futur changement de fichier d'application devra être réalisé après l'arrêt des écritures et la vérification de l'instantané choisi.

Sur une copie temporaire de la base du projet, le ticket `#1` et ses neuf valeurs sont restés identiques. `integrity_check` a renvoyé `ok` et `foreign_key_check` n'a signalé aucune violation. La relance a laissé les octets de la copie inchangés. La restauration dans un troisième fichier a retrouvé la V1 et ses valeurs. L'original est resté à sa version `0` avec la même empreinte SHA-256. Le seul événement reconstruit est `importe_v1`, daté du moment de la migration. Les tables d'analyses, de sources et de validations restent vides pour cet historique. La modalité, la confirmation de la description et les décisions humaines antérieures restent inconnues.

## Fonctions préparées pour Streamlit

| Fonction de `BaseTicketsV2` | Usage |
| --- | --- |
| `creer_ticket`, `consulter_ticket`, `lister_tickets` | Enregistrer une description confirmée et consulter les dossiers avec les décisions courantes. |
| `enregistrer_analyse` | Ajouter le résultat du moteur hybride et ses références RAG dans la même transaction. |
| `enregistrer_sources_rag` | Ajouter des références à une analyse existante, avec des rangs distincts. |
| `enregistrer_validation` | Ajouter une nouvelle décision de catégorie, de priorité ou de réponse, avec justification explicite. |
| `changer_statut` | Changer le statut avec un motif et l'alias du technicien. |
| `historique_ticket` | Lire l'ensemble cohérent des analyses, sources, décisions et événements d'un ticket. |
| `indicateurs` | Calculer les volumes, modalités et statuts, les décisions humaines V2 et la confiance moyenne du dernier instantané ML par ticket disposant d'un score. |
| `supprimer_ticket` | Purger explicitement le ticket et ses dépendances sur la base V2. |

La V2 exige un chemin explicite vers une base déjà migrée. Les vues de lecture conservent les noms historiques utiles à l'interface, avec des champs supplémentaires de provenance. `modules/base.py` et `app.py` restent intacts et continuent de travailler selon leur contrat V1. L'intégration ultérieure devra basculer les écritures vers `BaseTicketsV2`, afin que les opérations de l'interface alimentent les nouvelles tables.

## Repli Vision et confidentialité

Si Vision rejette le JSON, `ResultatVision` conserve le statut d'échec et peut garder la réponse brute en mémoire pour la relecture. Le flux de reprise affiche la capture et le statut de rejet. L'utilisateur saisit une version corrigée, puis la confirme. `analyser_description_vision` exige ce consentement à l'analyse, refuse les contrôles Unicode inattendus et préserve séparément le statut, la réponse brute non validée et la description confirmée. La reprise d'une extraction rejetée utilise seulement le moteur local. Le test reproduit hors ligne le JSON réel du VPN `809`, y compris `U+0083`. Le succès de cette reprise correspond à une analyse de texte corrigé. Le smoke test Vision complet reste non validé.

Le stockage V2 limite les données aux faits nécessaires à l'analyse et à sa traçabilité. Le dépôt conserve une copie filtrée de la description ou des textes du technicien, des champs métier, des scores et des identifiants de fiches. Il ne conserve automatiquement ni les médias, ni le JSON brut Vision, ni la transcription initiale, ni les corps d'erreur fournisseurs, ni les clés API. Les valeurs sont envoyées avec des paramètres SQL. Le filtrage reste heuristique et demande une relecture des données avant confirmation. Les valeurs du fichier V1 et de sa sauvegarde sont reprises pour préserver l'historique et doivent bénéficier des mêmes restrictions d'accès. [Paramétrage des valeurs avec sqlite3](https://docs.python.org/3.12/library/sqlite3.html#how-to-use-placeholders-to-bind-values-in-sql-queries)

La politique proposée pour le groupe est de conserver les tickets résolus 90 jours, puis d'examiner leur purge. Les sauvegardes de travail peuvent suivre une fenêtre de 30 jours à valider avec le groupe et selon les obligations applicables. La purge explicite supprime en cascade les données liées dans la base active. Cette suppression logique ne garantit ni l'effacement des pages libérées sur le support, ni le retrait des copies présentes dans les sauvegardes, exports ou journaux système. Restreindre les permissions d'accès aux bases et aux instantanés, les exclure des partages et gérer séparément l'expiration des sauvegardes. Aucune purge automatique n'est active.

L'historique couvre les écritures réalisées par le dépôt V2. Il ne reconstitue pas la chronologie V1 et ne journalise pas les lectures. L'alias technicien est renseigné par l'appelant, sans preuve d'identité. SQLite seul ne fournit ni authentification ni journal inviolable. Un opérateur ayant les droits sur le fichier peut modifier son contenu ou son schéma. Une purge autorisée retire aussi les événements associés.

## Vérification

Les tests utilisent des bases temporaires. Ils couvrent notamment le rollback après DDL, la relance idempotente, la restauration, les contraintes relationnelles, l'historique et les indicateurs. La reprise Vision rejoue une réponse fictive réellement reçue avec un client simulé. Le test réel Whisper reste prévu pendant l'intégration Streamlit.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```
