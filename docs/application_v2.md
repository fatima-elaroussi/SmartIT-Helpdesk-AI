# SmartIT Helpdesk AI V2.0

## Lancer l’application

Depuis `C:\Users\pc\SmartIT-Helpdesk-AI`, utiliser Python 3.12.7 dans `.venv312`. Streamlit 1.68.0 fournit les composants natifs, dont le microphone, les importations et `AppTest`. La commande ci-dessous utilise une écoute locale et désactive la télémétrie Streamlit. [Composant microphone Streamlit](https://docs.streamlit.io/develop/api-reference/widgets/st.audio_input), [Tests Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m streamlit run app_v2.py --server.address 127.0.0.1 --browser.gatherUsageStats false --theme.base light --theme.primaryColor "#205EBE"
```

Ouvrir `http://127.0.0.1:8501`. L’application utilise `tickets_v2.db` à la racine du projet. `SMARTIT_V2_DB_PATH` permet de désigner une autre base V2, notamment une copie de test. L’application refuse `tickets.db` comme base V2 et indique si le fichier attendu manque. Le point d’entrée V1 reste `app.py`.

La base V2 de travail a été produite avec le script de migration et `tickets_v1_avant_v2.db` constitue sa sauvegarde V1 séparée. Les fichiers `.db` sont ignorés par Git. Pour provisionner une nouvelle destination à partir de la V1, suivre la [procédure de migration et de restauration](gouvernance_donnees_v2.md) vers des noms encore libres. Le schéma `002` livré avec cette première base de l’application inclut la clé de soumission et la mesure du recours à Gemini. Une ancienne copie d’audit V2 ne contient pas ces colonnes.

## Déclaration d’incident

Le parcours affiche quatre étapes, de la saisie à la création du ticket. La barre de confiance situe le score par rapport au seuil de routage. Une catégorie sous ce seuil demande une relecture, et le statut de validation reste affiché séparément. Chaque fiche RAG détaille la solution, les précautions et la documentation associée.

- **Texte**. Saisir la description, indiquer l’impact et l’urgence si disponibles, confirmer et lancer l’analyse. Les axes inconnus restent inconnus et la priorité métier indique qu’elle doit être vérifiée si le calcul est indéterminé.
- **Audio**. Enregistrer via le microphone ou importer un WAV, MP3 ou M4A. Après autorisation explicite et clic sur **Transcrire avec Groq**, corriger la transcription avant de confirmer. L’enregistrement passe au fournisseur avant tout filtrage du texte. Le navigateur doit autoriser l’accès au microphone. [Guide audio](audio_v2.md)
- **Image**. Importer une capture PNG, JPEG ou WEBP. Saisir les rectangles de masquage dans l’aperçu orienté et inspecter l’aperçu exact après masquage. Le clic sur **Analyser la capture** exige la vérification de l’aperçu et un accord d’envoi distinct. L’extraction reste séparée de la description éditée. En cas de rejet ou d’indisponibilité, saisir une description et la confirmer pour le repli local. [Guide Vision](vision_v2.md)

Le résultat présente la catégorie et la confiance ML de `v2-exp-001`, le seuil, le routage, le deuxième avis Gemini quand il existe, la priorité métier, les fiches RAG et leurs précautions. Les scores RAG mesurent une similarité cosinus. Le statut reste **À valider** jusqu’à une décision humaine. Le clic **Créer le ticket** enregistre le ticket, l’analyse et les références dans une transaction. Une clé unique de soumission rend la répétition de ce clic idempotente sur le même brouillon.

Si une classification échoue, la déclaration affiche le motif du moteur, distingue le modèle chargé du modèle configuré et permet **Relancer l’analyse locale** sur la même description. Le RAG et la priorité métier restent accessibles. Sur le ticket long qui signale l’erreur VPN Windows `809`, le modèle direct et AppTest ont donné **Réseau et VPN**, avec une confiance de **62,03 %**, sans Gemini. Le test rejoue la description entière et la fiche retournée avec les artefacts locaux réels.

Sous Windows, en cas de refus de lecture sur les métadonnées, vérifier les droits du compte qui exécute Streamlit sur `modele_categorie.json` et `modele_categorie.joblib` dans `modeles/experimental_v2/v2-exp-001/`. Une session AppTest lancée par un autre compte peut avoir des droits différents. Une fois les droits de lecture rétablis, la relance retente le chargement et les vérifications d’intégrité. [Commande icacls](https://learn.microsoft.com/fr-fr/windows-server/administration/windows-commands/icacls)

Les résultats restent dans `st.session_state` au fil des interactions. Une modification de la description, des axes ou de la source invalide l’analyse affichée. Une modification de l’aperçu impose de vérifier de nouveau son masque avant envoi. Les appels externes dépendent de leur bouton et d’un accord explicite. Après création, **Déclarer un autre incident** ouvre un nouveau brouillon. La base conserve la description confirmée filtrée et les données métier. Les médias et les réponses brutes restent hors de la base.

## Services externes et confidentialité

Tous les services externes sont désactivés par défaut. L’application lit les variables déjà disponibles dans l’environnement du processus. Les indicateurs de la barre latérale affichent les états **désactivé**, **clé ou modèle manquant**, ou **configuré**. « Configuré » indique la présence des options locales. L’accès au fournisseur est vérifié lors d’une action autorisée.

| Service | Activation et configuration |
| --- | --- |
| Groq audio | `SMARTIT_AUDIO_ACTIVE=1`, `GROQ_API_KEY`, modèle `SMARTIT_AUDIO_MODELE` par défaut `whisper-large-v3` |
| Gemini Vision | `SMARTIT_GEMINI_VISION_ACTIVE=1`, `GEMINI_API_KEY` ou `GOOGLE_API_KEY`, modèle `SMARTIT_GEMINI_MODELE_VISION` par défaut `gemini-3.5-flash-lite` |
| Gemini texte | `SMARTIT_GEMINI_CLASSIFICATION_ACTIVE=1` pour le deuxième avis ou `SMARTIT_GEMINI_ASSISTANCE_ACTIVE=1` pour l’assistance, clé Gemini et `SMARTIT_GEMINI_MODELE` explicite |

L’accord d’envoi audio ou image est distinct de l’accord Gemini texte, qui n’autorise que la description filtrée pour l’analyse courante. Le filtrage ne protège pas les données prononcées ou visibles dans un média déjà envoyé. Un incident réseau laisse disponible le parcours local. Les médias des composants natifs restent en mémoire pendant l’interaction et le brouillon est réinitialisable. Le test réel de Whisper reste reporté. Le smoke test Vision complet reste non validé. Aucun appel réel n’a été réalisé pendant l’intégration.

Les badges **Gemini classification** et **Gemini assistance RAG** indiquent les réglages indépendamment. Pour vérifier uniquement l’assistance, lancer l’application avec `SMARTIT_GEMINI_MODELE=gemini-3.5-flash-lite`, `SMARTIT_GEMINI_ASSISTANCE_ACTIVE=1`, `SMARTIT_GEMINI_CLASSIFICATION_ACTIVE=0` et `SMARTIT_GEMINI_TENTATIVES=1`. Dans la déclaration Texte, saisir un ticket fictif sur le VPN Windows erreur 809, confirmer la description, autoriser Gemini et cliquer sur **Analyser le ticket**.

La section **Assistance Gemini avec RAG** affiche le statut, le diagnostic s’il a été fourni, les questions, les étapes documentées et les références effectivement retenues. En cas d’échec HTTP, elle affiche le code de la dernière tentative lorsque le SDK le fournit, avec un message local. La section **Fiches retrouvées localement** reste disponible pour la consultation, y compris lorsque l’assistance est indisponible.

## Espace technicien

La file se filtre par statut et modalité. La recherche porte sur l’identifiant, la description et les catégories disponibles. Le dossier affiche la description confirmée ou indique sa provenance historique, puis les analyses et références, le seuil, la version, les axes métier et la chronologie. Pour déposer une décision, saisir un alias et une justification, puis choisir les champs à confirmer ou corriger. La résolution exige de renseigner la catégorie et la priorité et enregistre la décision et le changement de statut dans la même transaction. Une nouvelle décision conserve celles qui l’ont précédée et les prédictions initiales.

Cet espace est **démonstratif**. L’alias n’est pas une authentification et l’écoute locale ne fournit pas de contrôle d’accès entre utilisateurs du même poste. La gouvernance, la purge et la restauration sont décrites dans [Gouvernance des données V2](gouvernance_donnees_v2.md).

La file indique la provenance de la catégorie et de la priorité. Les dates V2 sont converties vers `Africa/Casablanca` avec leur décalage UTC. Les dates historiques sans fuseau conservent l’heure enregistrée. La chronologie permet de déplier les événements et de relire les justifications en entier, avec les références de l’analyse et de la décision.

## Tableau de bord et dénominateurs

Le tableau de bord regroupe les indicateurs opérationnels, les statistiques des incidents et la supervision de l’IA. Les graphiques ont une vue tabulaire dépliable. Le sélecteur permet de choisir les valeurs au dossier, les prédictions et les règles métier, ou les décisions humaines.

| Indicateur | Définition |
| --- | --- |
| Total, nouveaux, en cours et résolus | Dossiers de SQLite V2, historique inclus. Chaque statut est compté tel qu’il est enregistré. |
| Taux de résolution | Tickets résolus divisés par le total de tickets. |
| Catégorie et priorité au dossier | Une valeur par ticket et par graphique. La dernière décision humaine V2 renseignée est prioritaire, puis vient la valeur historique V1, puis la catégorie ML ou la priorité métier de la dernière analyse. La légende indique la provenance. Sans valeur disponible, le ticket figure sous **Non renseigné**. |
| Catégories prédites et priorités métier | Valeurs de la dernière analyse, y compris pour un dossier déjà arbitré. **À vérifier** représente un calcul métier indéterminé. **Non renseigné** indique une valeur absente. |
| Catégories validées et priorités finales | Décisions humaines V2 renseignées. Les valeurs V1 restent identifiées comme historiques dans la vue au dossier. |
| Modalités | Modalité enregistrée par ticket. Une modalité historique absente figure sous **Inconnue**. |
| Recours effectif à Gemini texte | Analyses avec au moins une réponse du fournisseur, même en erreur HTTP, divisées par les analyses dont le compteur est renseigné. Une erreur de connexion sans réponse n’est pas comptée comme recours confirmé. La mesure porte sur la classification et l’assistance texte. |
| Confiance ML moyenne | Moyenne des scores disponibles sur la dernière analyse de chaque ticket. La V1 ne fournit pas de provenance suffisante pour ce calcul. |
| Correction humaine | Tickets ayant au moins une décision comparable qui modifie la catégorie ML ou une priorité métier déterminée, divisés par les tickets ayant au moins une décision comparable liée à une analyse. |
| Désaccords ML/Gemini | Analyses dont les deux catégories diffèrent, divisées par les analyses où les deux catégories sont disponibles. |
| Évolution | Créations par jour. La V2 écrit en UTC. Pour la V1, la date utilisée est celle qui figure dans le dossier. Les dates manquantes sont comptées à part. |

Un ratio sans dénominateur et une moyenne sans score sont affichés par `—`. Un taux calculable sans événement est affiché à `0 %`. Le tableau de bord lit la base SQLite sélectionnée. Les données de recette de l’équipe y apparaissent lorsqu’elles ont effectivement été enregistrées.

## Vérifications

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

Les tests d’intégration utilisent des bases temporaires. Ils vérifient les trois espaces, les changements de description, la soumission atomique, la résolution, les indicateurs, les reruns et les parcours multimodaux avec des fournisseurs simulés. La capture micro par un navigateur et la qualité des services sur des données réelles restent à vérifier lors des essais contrôlés. L’évaluation scientifique finale est hors de cette phase.
