# Provenance et licences des données SmartIT

## Classification of IT Support Tickets (Zenodo)

Leonardo Santiago Benitez Pereira (2022), *Classification of IT Support Tickets*, version 2. DOI [10.5281/zenodo.7648117](https://doi.org/10.5281/zenodo.7648117). Licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Les quatre CSV de `data/raw/` sont conservés localement dans leur état d'origine. Le notebook 4 documente les opérations d'audit, les regroupements et la préparation expérimentale des partitions. Les CSV bruts sont réservés à une sauvegarde privée pendant la revue préalable à leur publication.

## IT Ticket Triage

`shreyabatra6/it-ticket-triage`, révision `fbf50955e7b6a8a8ee71fb236a87892cadd5af00`, [fiche du corpus](https://huggingface.co/datasets/shreyabatra6/it-ticket-triage). Licence Apache-2.0, texte conservé dans `data/raw/it_ticket_triage/LICENSE-APACHE-2.0.txt`.

Les fichiers bruts, la fiche descriptive et le manifeste de provenance sont archivés dans `data/raw/it_ticket_triage/`. SmartIT a sélectionné 146 tickets du corpus d'entraînement, traduit leurs descriptions en français, projeté les étiquettes dans sa taxonomie et rapproché des familles d'incidents. Ces adaptations et les propositions métier restent soumises à validation humaine. Les notebooks 5 à 8 et `data/processed/dataset_v2_metadata.json` documentent cette préparation.

## Corpus SmartIT et base documentaire

Le corpus historique et ses variantes sont des données synthétiques produites pour le projet. Les candidats V2 combinent le corpus historique et les traductions de Triage. Les fiches de connaissances V2 conservent leurs références documentaires dans `data/knowledge/base_solutions_v2.csv` et leur statut de proposition à relire.

Les fichiers de données signalés pour vérification avant publication sont préservés à l'identique dans la sauvegarde locale privée. Le manifeste de sauvegarde relie chaque copie à son chemin d'origine et à son empreinte SHA-256.
