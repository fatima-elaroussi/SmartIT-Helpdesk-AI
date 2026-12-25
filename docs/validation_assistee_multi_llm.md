# Évaluation exploratoire des propositions de deux LLM

**État au 22 décembre 2026.** Pilote réel de 30 tickets achevé, puis réévalué hors ligne avec la méthodologie par dimension. Les 51 avis valides et les neuf erreurs du journal initial sont conservés. Le corpus de 375 candidats, le modèle ML, les classeurs de relecture et le test indépendant de 108 tickets restent inchangés. Les données simulées historiques restent séparées.

## Objectif et périmètre scientifique

Le Notebook 9 prépare une comparaison appariée de `gemini-3.5-flash-lite` et `openai/gpt-oss-120b`. Les deux modèles recevront chacun le même corps français filtré et le corps anglais filtré lorsqu'il existe. Les identifiants, groupes, labels sources/candidats, priorités candidates, prédictions du SVM et avis de l'autre fournisseur restent hors de leur message. Les règles du guide SmartIT sont communes aux deux prompts. Les modèles proposent catégorie, impact, urgence, qualité de traduction, justification et listes d'incertitudes. « À arbitrer » est une abstention de catégorie, « Hors périmètre » indique un cas exclu de la grille et les deux axes acceptent une valeur inconnue. La priorité est calculée localement par `modules.priorite.calculer_priorite`.

Le protocole initial prévoyait des lectures humaines indépendantes et des arbitrages humains. Cette expérience ajoute des avis automatiques pour orienter les relectures. La concordance de deux modèles mesure leur accord et reste compatible avec des erreurs communes, notamment des biais d'entraînement ou du prompt partagé. Les arbitrages et validations définitives restent humains, avec alias, date et justification dans les supports existants. Toute décision automatisée garde la mention « Non validé ». Le protocole indépendant des 108 tickets demeure séparé de ce corpus de développement. Il n'y a ni accuracy ni F1 calculés dans cette expérience.

## Échantillon et indépendance

La graine 42 détermine un tri par SHA-256 des identifiants à l'intérieur d'une strate. Par catégorie candidate, sélectionner trois tickets locaux et deux Triage, en préférant à chaque tirage un groupe encore absent du lot. Les 30 tickets représentent ainsi cinq tickets par catégorie, 18 historiques et 12 Triage, et 30 groupes distincts dans le lot actuel. La strate candidate sert uniquement à sélectionner les tickets localement. L'échantillonnage équilibré est exploratoire et ne représente pas nécessairement la distribution du corpus ou d'un environnement de production.

## Confidentialité et préparation d'un appel réel

Les noms détectables (signatures et mentions de responsables), coordonnées, références de tickets, dossiers reconnaissables, chemins personnels, liens, adresses réseau, clés, secrets repérables et contenus suspects sont traités localement. Les masques bilingues des personnes sont appliqués de manière cohérente dans les deux textes, et les codes techniques comme 809 sont préservés. Le filtrage existant `proteger_texte` est réutilisé et les anomalies Unicode sont contrôlées. Un texte bloqué reste absent des requêtes. Le masquage peut modifier la lisibilité et empêcher certaines vérifications de traduction. Les regex ne peuvent pas établir l'anonymisation totale des noms libres, références internes, données implicites ou obfuscations. Relire le contenu préparé avant son autorisation. Les fichiers de préparation peuvent contenir des informations résiduelles et restent locaux.

Le mode par défaut est simulé et ne lit aucune clé. Une exécution future préparée avec `--mode preparer` écrit localement les corps filtrés et imprime une empreinte du lot, construite à partir des textes, du prompt, du schéma et des paramètres. L'exécution réelle requiert l'option explicite d'autorisation et l'empreinte exacte de ce lot relu. La clé est lue en mémoire depuis `.env` et utilisée uniquement dans l'en-tête du fournisseur officiel. Les URL et corps d'erreurs bruts ne sont pas stockés. Les réponses sont aussi filtrées en sortie et les exports CSV protègent les valeurs susceptibles d'être interprétées comme des formules Excel.

La préparation du pilote utilise la version de masquage v3. La relecture du lot a motivé le filtrage complémentaire des noms dans le contexte d'un départ, des signatures avec service, des alias de boîte, des chemins et des emplacements. Les messages de refus d'authentification explicitement dépourvus de valeur secrète sont conservés, et les pieds de message mobiles sont retirés. Le mode de préparation produit aussi `audit_confidentialite.json`, qui consigne les types de signaux et l'empreinte sans restituer les secrets. Un contrôle résiduel est répété avant toute campagne réelle. Les résultats du pilote simulé antérieur restent documentés avec leur propre version de masquage dans le manifeste.

## Méthodologie actuelle de validation par dimension

Le SVM V2 prédit la catégorie. La priorité opérationnelle dépend de deux axes humains distincts selon la matrice métier. Le pipeline révisé conserve les avis originaux des LLM, puis attribue un statut, une proposition provisoire et une action pour chacune des six dimensions. Les statuts des autres champs ne disqualifient pas un accord de catégorie métier.

| Dimension | Règle de décision |
|---|---|
| Catégorie | Consensus automatique provisoire si les deux avis et la catégorie candidate concordent sur une catégorie métier. Consensus différent ou désaccord entre LLM à arbitrer. Avis absent à compléter. Une abstention, un hors-périmètre ou une ambiguïté explicitement liée à la catégorie déclenche un arbitrage. |
| Impact | Accord provisoire sur une valeur connue, désaccord à arbitrer, axe inconnu à clarifier ou avis manquant à compléter. |
| Urgence | Même règle que pour l'impact. Toute urgence inconnue est conservée. |
| Priorité | Calcul local après accord des deux axes connus. Si un axe reste indéterminé, conflictuel ou manquant, la proposition reste « À vérifier ». La comparaison avec la priorité candidate est affichée et le recalcul intervient après résolution des axes. |
| Traduction | Pour les 12 traductions, accord provisoire sur « Fidèle », correction ou désaccord à arbitrer, avis manquant à compléter. Les descriptions directement françaises portent « Sans objet ». |
| Groupement | Contrôle humain par groupe distinct. Les avis d'origine portaient sur des descriptions individuelles et ne permettent pas de valider les familles d'incidents. Aucun groupement n'est confirmé automatiquement. |

Les listes d'ambiguïtés et d'informations manquantes du contrat initial sont libres et ne précisent pas systématiquement le champ concerné. La catégorie est mise en arbitrage lorsque le modèle s'abstient ou signale explicitement une ambiguïté de catégorie. Les autres remarques restent visibles et font partie du contrôle humain. Un avis isolé qui contredit la catégorie candidate est transmis à l'arbitrage même lorsque le second avis est absent.

Un contrôle déterministe de 20 %, arrondi à l'entier supérieur, est réalisé séparément sur les accords connus de catégorie, d'impact, d'urgence et de traduction fidèle. La graine 42, le champ et l'identifiant déterminent l'ordre du tirage. Les désaccords et abstentions sont à arbitrer et les inconnues à clarifier en conservant leur sens. Les avis manquants restent en attente, à l'exception des contradictions explicites qui exigent un arbitrage ciblé. Les exigences de relecture humaine de groupement demeurent. Les charges sont des nombres d'actes de relecture estimés par dimension et peuvent se chevaucher sur un même ticket. Le recalcul déterministe de la priorité n'exige aucune décision humaine supplémentaire après validation des axes.

### Résultats du pilote réel, avant et après

| Indicateur | Méthode initiale globale | Méthode par dimension |
|---|---:|---:|
| Avis réels valides | 51 | 51 |
| Paires valides | 21 | 21 |
| Concordance de catégorie parmi les paires | 100 % | 100 % |
| Kappa de catégorie | 1,000 | 1,000 |
| Cas classés globalement ambigus | 21 | Statuts par champ |
| Catégories en consensus provisoire | Non isolées | 21 |
| Catégories en attente de Gemini | Non isolées | 9 |
| Contrôles de catégorie immédiats | Non isolés dans les 30 tickets ciblés | 6 (5 échantillonnés, 1 arbitrage) |
| Contrôles d'impact immédiats | Non isolés | 9 |
| Contrôles d'urgence immédiats | Non isolés | 18 |
| Recalculs de priorité différés | Non isolés | 27 |
| Contrôles de traduction immédiats | Non isolés | 2 |
| Groupes non évalués à vérifier | Non isolés | 30 |
| Validations humaines définitives | 0 | 0 |

Le ticket `it_ticket_triage/tkt-00077` reste en attente de Gemini et doit être arbitré en raison du désaccord entre le seul avis disponible (Accès et mots de passe) et la catégorie candidate (Messagerie). Les cinq autres contrôles de catégorie sont échantillonnés parmi les 21 consensus. Les huit autres avis Gemini manquants sont différés. Le passage de 30 relectures potentielles de catégorie à six relectures immédiates correspond à une réduction estimée de 80 % sur cette dimension. Cette estimation ne mesure pas une réduction globale du temps humain. Les 30 groupes demeurent à vérifier, et l'ensemble des autres actions reste visible. Aucune validation humaine n'est inscrite.

Pour le pilote, les 51 avis disponibles comportent zéro impact explicitement inconnu et au moins une urgence inconnue dans 21 tickets. Sur les 21 paires, 17 urgences sont indéterminées et quatre accords d'urgence sont connus. Les neuf avis manquants restent distincts des inconnues. La priorité est calculable de manière provisoire pour trois tickets, les 27 autres restent « À vérifier ». Même une priorité calculée identique avec des axes divergents doit attendre leur résolution.

Les fichiers initiaux sont conservés dans `outputs/notebook9_validation_assistee/pilote_reel/`. La réévaluation se trouve dans `pilote_reevalue_reel/`, avec le cache initial copié à l'identique, les empreintes de provenance, les statuts et actions par dimension, les files de contrôle des catégories et des avis en attente, les graphiques et un classeur distinct. Ces sorties sont privées et exclues de Git. Le prompt, le schéma et le contenu des réponses historiques ne changent pas. Les métriques de concordance et Kappa brutes restent identiques. 

## Méthode initiale historique et métriques d'accord

Le schéma JSON strict est vérifié localement (types, champs supplémentaires, clés dupliquées, longueurs, applicabilité de la traduction). Une erreur technique, un quota, une réponse invalide ou un texte bloqué produit un avis absent. Dans la méthode initiale, la comparaison globale examinait les cinq champs, priorité calculée incluse. Toute abstention, priorité indéterminée, traduction à arbitrer, ambiguïté ou information manquante produisait un cas ambigu. Les divergences entre avis étaient également indiquées par le champ d'accord. Ce résultat global est conservé comme référence historique de la comparaison avant/après.

Les taux et kappa nominaux par champ utilisent seulement les paires d'avis valides. Pour la traduction, le dénominateur est limité aux tickets traduits. Les inconnues et abstentions constituent des modalités explicites. Un kappa non défini reste absent. Le taux de désaccord complet est le complément du taux d'accord complet parmi les paires valides, même si une ligne porte aussi un signal d'ambiguïté. La distribution inclut les avis absents. La synthèse indique les effectifs, les latences cumulées des tentatives journalisées, tokens connus et coûts estimés, avec comptage des usages manquants. Les figures de simulation ne mesurent aucune performance des modèles.

## Cache, quotas et tarifs

Un cache SQLite dédié, distinct des bases de tickets, journalise les tentatives et les avis validés localement. La clé inclut le mode, le fournisseur, le modèle, les textes filtrés, le corpus, le prompt et les paramètres. Les réponses structurées filtrées, états, horodatages, empreintes de réponse, mesures techniques et quotas connus sont conservés. Un HTTP 429 suspend le fournisseur pour le lancement et conserve un éventuel `Retry-After`. Pour une future campagne autorisée, `--relances-503 2` permet au plus deux relances par avis après une première erreur 503, avec temporisation exponentielle de 2 puis 4 secondes (ou le délai `Retry-After` numérique s'il est supérieur). Les erreurs 503 précédentes sont comptées dans cette limite persistante et chaque tentative est comptée dans le plafond d'appels par fournisseur et les limites RPM/TPM. Le réglage par défaut reste zéro relance 503. Une tentative réelle réservée dont le résultat n'a pas été enregistré à cause d'une interruption reste incertaine, afin d'éviter une double requête automatique. Examiner le cache avant toute reprise de ce cas. Les limites RPM, TPM et appels par fournisseur sont réglables. Les appels concurrents sur une même clé sont évités par la réservation SQLite.

Le cache réel commun aux lots de 30 et 375 permet de réutiliser les avis du pilote lorsque leurs empreintes concordent avec celles de la campagne complète. Si les 60 avis du pilote sont déjà définitifs, il reste 690 nouvelles requêtes pour les 345 autres tickets. Les limites locales de débit et d'appels s'appliquent par lancement, avec une fenêtre glissante de 60 secondes et une estimation des tokens réservés. Utiliser un seul processus de campagne par compte pour respecter les quotas partagés et les autres usages.

Les deux appels GET de catalogue authentifiés le 22 décembre 2026 ont confirmé HTTP 200 pour les deux modèles. Ils n'ont révélé aucun en-tête de quota d'inférence. Les plafonds d'entrée/sortie de contexte ne sont pas des quotas restants. Gemini publie les limites actives dans AI Studio, au niveau du projet. Groq publie des repères généraux pour GPT-OSS 120B (10 RPM, 100 RPD, 8 000 TPM et 200 000 TPD), mais la console de l'organisation et les en-têtes d'inférence déterminent les limites réellement applicables. À 100 requêtes quotidiennes disponibles, 375 tickets demanderaient au moins quatre journées de quota Groq. Les tentatives et autres usages doivent être comptabilisés.

Les tarifs standard hors cache, en USD pour un million de tokens d'entrée/sortie, sont 0,30/2,50 pour Gemini et 0,33/0,71 pour Groq. L'estimateur utilise approximativement 3 octets par token pour le prompt, les textes et le schéma, plus une marge de 100 tokens, et présente des scénarios à 500 et 1 536 tokens de sortie comprenant le raisonnement éventuel. Ce sont des ordres de grandeur, pas une facture ni une borne garantie. Les offres gratuites éventuelles, taxes, retries et coûts de traitement cachés peuvent changer les montants. Le pilote réel devra recalculer les coûts à partir des `usageMetadata` Google et `usage` Groq avant le passage à 375.

Sources tarifaires et techniques consultées le 22 décembre 2026 — [Gemini modèle et tarifs](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [Gemini limites](https://ai.google.dev/gemini-api/docs/rate-limits), [Groq GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b), [Groq limites](https://console.groq.com/docs/rate-limits), [Groq sorties structurées](https://console.groq.com/docs/structured-outputs).

## Reproduction locale

Depuis la racine avec Python 3.12.7 du projet, la commande suivante relit le pilote initial en lecture seule, vérifie la correspondance des empreintes et recalcule les décisions sans requête externe.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.validation_assistee_multi_llm --mode reevaluer --taille 30
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p test_validation_assistee_multi_llm.py -v
```

Le fichier Excel est généré avec le runtime Artifact Tool local. `SMARTIT_ARTIFACT_NODE_DIR` peut indiquer son répertoire lorsque son chemin habituel diffère. Le paramètre `--sans-excel` permet de reproduire les CSV et figures seuls. Les résultats de la réévaluation sont dans `outputs/notebook9_validation_assistee/pilote_reevalue_reel/`. Les simulations historiques restent dans `pilote_simule/`. `--mode preparer` ne fait aucun appel et présente le lot filtré à relire. Aucune nouvelle exécution réelle n'est autorisée pour cette étape. Une campagne réelle ultérieure écrira dans un dossier distinct `pilote_validation_reel/` ou `complet_validation_reel/` pour conserver le résultat initial. Avant de l'utiliser, confirmer les quotas et le budget, relire les corps filtrés et autoriser explicitement l'empreinte du lot.

## Reprise sélective du pilote et stratégie d'extension

La reprise autorisée ultérieurement concerne exclusivement les neuf avis Gemini initialement absents du lot de 30 déjà approuvé. Le script `scripts/reprendre_gemini_pilote.py` vérifie l'empreinte du lot, compare les 60 entrées initiales à l'instantané privé et exclut les 51 avis valides des nouvelles requêtes. Aucun transport Groq n'est accessible depuis cette reprise. Le budget persistant couvre une tentative de reprise, puis au maximum deux relances sur HTTP 503 par ticket, soit 27 nouvelles requêtes au maximum. Les temporisations de 2 puis 4 secondes respectent le délai numérique `Retry-After` si celui-ci est supérieur ; la fenêtre RPM/TPM est conservatrice. Un 429 suspend la reprise. Une tentative interrompue réservée reste à vérifier et compte dans le plafond. Une erreur autre que 503 met fin aux relances automatiques de ce ticket. Le script est réexécutable dans le même périmètre sans dépasser le budget cumulé ni répéter un avis obtenu. Sans le drapeau d'autorisation, il génère seulement les résultats à partir du cache.

Les nouveaux résultats sont conservés dans `pilote_reprise_gemini_reel/`, à côté des deux jeux historiques. Le fichier `relecture_categories_aveugle.csv` contient exclusivement les identifiants locaux et descriptions anonymisées, pour les contrôles de catégorie immédiats. La relecture humaine de catégorie peut être déposée avant consultation des propositions ou des catégories candidates.

Pour une future campagne de 375 tickets, le déroulement recommandé est le suivant.

1. Achever le contrôle humain du pilote et examiner les avis Gemini éventuellement encore absents. Conserver les trois dossiers distincts de résultats du pilote. Fixer le prompt, le schéma et les paramètres scientifiques ; toute révision de ces éléments crée une nouvelle empreinte de cache.
2. Préparer le lot complet localement, relire les textes filtrés et faire approuver l'empreinte de ce lot. La préparation seule n'implique aucun appel d'annotation.
3. Lancer des tranches de 30 nouvelles tentatives maximum par fournisseur, relances comprises, à 2 RPM et 6 000 TPM estimés. Maintenir le cache réel commun. Un avis déjà valide et compatible avec l'empreinte est repris automatiquement. Contrôler le compteur des requêtes et les en-têtes de quota après chaque tranche.
4. Respecter le quota Groq effectivement observé pendant le pilote (100 requêtes, 8 000 tokens par minute ; 70 requêtes restantes au dernier appel initial). Le solde peut évoluer et doit être vérifié avant la campagne suivante. Les quotas quotidiens Gemini n'ont pas été révélés par les appels ; les 503 restent des erreurs de disponibilité d'origine non déterminée. Examiner les essais et limiter les nouvelles tranches si les erreurs persistent.
5. En cas d'interruption, réutiliser les avis du cache, examiner les tentatives réservées ou les délais d'attente incertains et reprendre sur les demandes restantes après vérification des quotas. Les tentatives déjà facturables continuent à compter dans les budgets. Ne pas relancer automatiquement les avis épuisés ou les réponses invalides.
6. Après chaque tranche, conserver un relevé horodaté des nouveaux appels, paires valides, erreurs, coûts connus et charges de contrôle par dimension. Élargir uniquement lorsque les contrôles de catégorie et la couverture technique sont jugés suffisants.

La campagne de 375 reste distincte de la reprise du pilote et nécessite sa propre autorisation.

### Résultat de la reprise réelle du 22 décembre 2026

La campagne sélective s'est terminée après 14 nouvelles requêtes Gemini, dont huit succès et six erreurs 503. Les 30 avis Groq et 21 avis Gemini initialement valides sont inchangés. Le seul avis Gemini demeurant absent a épuisé les trois tentatives de reprise autorisées. Le cache contient 74 tentatives historiques et 59 avis valides sur 60 emplacements. La reprise a duré environ 6 min 07 s, pour un coût standard connu de 0,00424 USD, hors usage indisponible sur six erreurs.

L'accord de catégorie est de 28/29 paires (96,55 %, kappa 0,959), avec 28 consensus provisoires, un désaccord et un avis absent. La file de contrôle de catégorie contient sept tickets, six consensus échantillonnés et un arbitrage. La charge estimée par dimension est de sept contrôles de catégorie, 14 contrôles d'impact, 25 contrôles d'urgence, zéro intervention distincte de priorité, trois contrôles de traduction et 30 contrôles de groupement. Vingt-sept priorités restent à recalculer après résolution des axes.

Pour obtenir deux avis valides sur 375 tickets, il reste au minimum 346 avis Gemini et 345 avis Groq (691 requêtes en cas de réussite immédiate). Les 345 nouveaux tickets nécessitent 690 requêtes ; l'autre avis concerne le ticket du pilote dont le budget de reprise est épuisé et doit être examiné séparément. Le coût des avis valides restants, estimé à partir des usages réels moyens, est d'environ 0,35 USD, sans nouvelle erreur ou relance. À 2 requêtes par minute et par fournisseur, la durée active minimale est voisine de trois heures, à répartir sur au moins quatre fenêtres quotidiennes de quota Groq de 100 requêtes. Le dernier quota Groq constaté le 22 décembre indiquait 70 requêtes restantes et 8 000 TPM de limite. Les quotas Gemini exacts restent inconnus.

## Préparation du corpus complet — 23 décembre 2026

Le script `scripts/campagne_multi_llm.py` prépare le corpus candidat de 375 tickets et 75 groupes en lecture seule. Le contrôle complémentaire déduit les noms de personnes, signatures et noms de sites à partir de contextes bilingues, recherche les alias de groupe, domaines, postes, identifiants explicites, coordonnées obfusquées et chaînes opaques. Il conserve les codes d'erreur techniques. Un texte présentant un signal résiduel est isolé intégralement, sans charge utile transmissible. Le rapport privé de confidentialité indique les types de signaux sans recopier les valeurs originales. Le lexique des personnes et sites est calculé localement et n'est pas stocké dans le code. Les masques ne garantissent pas une détection exhaustive de données implicites ou de tous les noms libres.

Le contrôle complet a trouvé 375 tickets admissibles, zéro ticket isolé, 106 descriptions ayant subi au moins un masquage ou une normalisation et 29 tickets bénéficiant de traitements complémentaires. Les 59 avis réels valides du pilote sont intégralement compatibles avec les textes filtrés et les paramètres scientifiques. Les 28 consensus de catégorie existants sont provisoires. Les 347 autres catégories demeurent non résolues dans le dataset préparé. L'empreinte de campagne couvre le corpus, le contrôle renforcé, les charges utiles, le prompt, le schéma et les paramètres. La clé de cache historique conserve sa version v3 pour les contenus identiques ; un texte modifié possède une nouvelle empreinte de contenu, donc une clé d'avis distincte.

Les livrables de préparation sont conservés dans `outputs/notebook9_validation_assistee/complet_preparer/`, dossier exclu de Git. Le dataset dérivé `dataset_annote_automatiquement_v1.csv` contient 375 lignes et les groupes d'origine, les valeurs provisoires disponibles et les statuts par dimension. Son empreinte et sa couverture sont dans `version_dataset.json`. Il reste un instantané partiel du cache et n'implique aucune annotation humaine. Le classeur de comparaison, les listes des consensus et des cas à arbitrer ou compléter, les actions par dimension, la matrice de concordance et le graphique de couverture sont calculés sur les seules réponses réelles existantes.

La préparation est reproductible hors ligne.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.campagne_multi_llm --mode preparer
```

La campagne réelle requiert l'autorisation explicite et l'empreinte exacte du lot complet relu :

```powershell
.\.venv312\Scripts\python.exe -B -u -X utf8 -m scripts.campagne_multi_llm --mode reel --autoriser-appels-reels --empreinte-lot-approuvee 242626d94ecad08fdffaf89298ffa4719e54d6613120e1fe28684994ec54f3db
```

Chaque lancement autorisé est borné à 30 nouvelles tentatives par fournisseur, avec deux relances 503 maximum, 2 RPM et 6 000 tokens réservés par minute. La fenêtre locale glissante est reconstruite à partir du journal. Pour Groq, une marge est maintenue avec un plafond local de 90 requêtes et 180 000 tokens connus ou réservés sur 24 heures. Les derniers en-têtes de quota sont pris en compte pendant leur fenêtre de validité. Un HTTP 429 suspend le fournisseur pendant le délai annoncé ou, en l'absence de délai, pendant une fenêtre conservatrice de 24 heures. Le verrou de campagne empêche plusieurs tranches simultanées ; le cache conserve les résultats au fil de chaque appel. Les tentatives incertaines et les avis ayant épuisé les relances restent en attente. La commande ne lance qu'une tranche : les tranches suivantes réutilisent exactement le même lot autorisé et le journal persistant.

Le budget préparatoire comprend les 691 avis théoriquement manquants, dont 690 avis planifiables automatiquement. L'avis Gemini initial épuisé reste isolé de ces nouvelles tentatives. L'ordre de grandeur à partir des usages observés est 0,35 USD ; les scénarios à 500 et 1 536 tokens de sortie par appel donnent environ 0,83 et 1,98 USD, hors relances et usages non retournés. Les tarifs standard du modèle Gemini (0,30/2,50 USD par million de tokens d'entrée/sortie) et Groq (0,33/0,71) ont été vérifiés le 23 décembre 2026. Les limites exactes du compte ne sont pas réinterrogées. Le journal Groq comporte la limite constatée de 100 RPD et 8 000 TPM et le solde historique de 70 requêtes le 22 décembre. Les quotas actifs Gemini doivent être consultés dans AI Studio si nécessaire. [Gemini tarifs](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [Gemini quotas](https://ai.google.dev/gemini-api/docs/rate-limits), [Groq tarifs](https://console.groq.com/docs/model/openai/gpt-oss-120b), [Groq quotas](https://console.groq.com/docs/rate-limits).

La préparation n'effectue aucun nouvel appel d'annotation. Les métriques initiales de couverture ne mesurent que les avis réels du pilote, et aucun Accuracy ou F1 n'est calculé sans référence indépendante.

## Contrainte de budget nul — 23 décembre 2026

Le budget autorisé de SmartIT est strictement de **0 DH**. Les estimations aux tarifs standard des sections précédentes sont des simulations de coût potentiel, sans preuve de facturation et sans autorisation de dépense. Les futurs appels d'annotation utilisent exclusivement Gemini Free Tier et Groq Free Tier (GPT-OSS 120B via Groq). Aucun appel à l'API OpenAI, aucun abonnement ou crédit payant et aucune activation de facturation ne sont autorisés.

Les métadonnées de catalogue et les relevés HTTP historiques ne confirment pas le plan effectif des comptes. Les plafonds Groq observés (100 RPD, 8 000 TPM) correspondent aux limites publiques gratuites mais ne prouvent pas à eux seuls le statut de facturation de l'organisation. Les limites exactes Gemini n'ont pas été fournies par les réponses de catalogue ou d'inférence. L'état de vérification est enregistré dans `complet_preparer/statut_offres_gratuites.json`.

Vérifications manuelles requises avant toute annotation réelle :

- Google AI Studio, pages [API keys](https://aistudio.google.com/api-keys) et [Projects](https://aistudio.google.com/projects). Identifier le projet de la clé utilisée dans le .env, confirmer le niveau Free et l'absence de compte de facturation actif lié à ce projet. Vérifier les limites de `gemini-3.5-flash-lite` dans [Rate limits](https://aistudio.google.com/rate-limit) et l'état éventuel de [Billing](https://aistudio.google.com/billing). Ne pas engager de mise à niveau.
- Groq, pages [Billing](https://console.groq.com/settings/billing/manage) et [Limits](https://console.groq.com/settings/limits). Identifier l'organisation de la clé utilisée, confirmer le plan Free, l'absence d'utilisation facturable ou de crédits payants et relever les limites actives pour `openai/gpt-oss-120b`.

Le module `scripts/budget_gratuit.py` bloque les lanceurs réels du Notebook 9 tant que la confirmation locale des deux offres gratuites n'existe pas. Une fois les informations confirmées par l'utilisateur, cette confirmation privée est associée aux empreintes des clés utilisées et aux quotas gratuits renseignés. Elle ne contient aucune clé en clair. Un changement de clé, une indication de facturation active ou de crédits payants, ou un quota manquant provoque un refus avant l'appel d'annotation. La confirmation locale ne constitue pas une interrogation du compte fournisseur : la gratuité dépend du plan effectif vérifié dans chaque console.

Les plafonds de tranches et de débit sont réduits au besoin selon les quotas gratuits confirmés. Les débits journaliers sont également bornés par le journal local et les en-têtes de quota disponibles. Un HTTP 429 suspend les traitements concernés. Les avis déjà reçus restent dans SQLite. La campagne complète et l'empreinte déjà préparée restent en attente de cette confirmation puis de l'autorisation de lancement. Rien ne modifie la configuration de facturation des fournisseurs.

Le 23 décembre 2026, l'utilisateur a confirmé manuellement les offres Free des projets Gemini Default Gemini Project et Groq Personal / Default Project. Quotas Gemini communiqués : 15 RPM, 250 000 TPM, 500 RPD, TPD non indiqué. Quotas Groq communiqués : 10 RPM, 8 000 TPM, 100 RPD, 200 000 TPD. La correspondance des clés actuellement configurées dans le fichier .env doit être établie avant d'autoriser le transport. Le fichier de confirmation privée n'est renseigné qu'après cette vérification.

Le lanceur progressif `scripts/suivre_campagne_multi_llm.py` enchaîne les tranches autorisées de 30 tentatives et tient un relevé local de leur couverture et de leurs quotas. Dès que les avis planifiables ou les plafonds disponibles sont épuisés, il s'arrête et produit le classeur courant. Une tranche peut faire avancer l'un des deux fournisseurs lorsque le second est suspendu. Les erreurs techniques autres que les 503 sont conservées pour examen, et les 429 peuvent être repris après disponibilité du quota. Le lanceur est soumis au même verrou de gratuité et d'empreinte du lot.
