# SmartIT Helpdesk AI V2.0 · Bilan de secours du 25 décembre 2026

## Objectif et architecture

SmartIT aide le support informatique à orienter les incidents, à déterminer leur priorité, à retrouver des procédures et à conserver les décisions du technicien. Le prototype fonctionne localement sous Windows. Les services externes enrichissent certains parcours avec le consentement de l’utilisateur.

| Composant | Fonction et preuves |
|---|---|
| Interface | `app_v2.py`, Streamlit 1.68.0, Python 3.12.7 et `assets/smartit_v2.css`. Déclaration, espace technicien, tableau de bord. La V1 historique reste dans `app.py`. |
| Classification | `modules/classification.py`, `modules/routage.py`, `modules/configuration.py`. V1 utilise le nettoyage historique et TF-IDF mots 1–2 avec une régression logistique. V2 utilise le texte français, TF-IDF caractères 3–5, SVM linéaire C = 0,5 et calibration sigmoïde. |
| Priorité | `modules/priorite.py`. Les neuf combinaisons de la matrice impact × urgence ont été vérifiées. Si un axe manque, la priorité reste « À vérifier ». La priorité ML historique est un repère complémentaire. |
| Recherche | `modules/similarite.py`, `modules/assistance_hybride.py`. Recherche locale jusqu’à trois fiches, seuil 0,30, prise en compte des passages contenant des codes documentés. |
| Persistance | `modules/base_v2.py`, `migrations/002_sqlite.sql`. SQLite V2 conserve les tickets, analyses, références, validations et événements. Les écritures sont transactionnelles. |
| Services | `modules/gemini_v2.py`, `modules/audio.py`, `modules/vision.py`. Second avis et assistance Gemini, Whisper via Groq, extraction Gemini Vision, contrôles Unicode et relecture. |

Le modèle `v2-exp-001` a été chargé avec vérification de son SHA-256, des six classes, de la calibration et de la version scikit-learn. Le seuil opérationnel est 0,60. Sous ce seuil, le moteur propose une relecture ou un deuxième avis si Gemini est disponible et autorisé. La décision du technicien reste distincte. Les entrées vides ou insuffisantes sont refusées.

## Données et travaux des dix notebooks

Les 240 tickets historiques d’entraînement ont donné 229 textes après retrait de 11 doublons. Le corpus candidat ajoute 146 tickets traduits de Triage, soit 375 descriptions et 75 groupes. Les 60 tickets historiques de test sont une référence secondaire. Les 56 fiches techniques portent le statut « Proposition IA à relire ». Les 36 requêtes de développement RAG ont des jugements proposés par IA. Les sources et choix de préparation sont documentés dans `data/ATTRIBUTIONS.md`, `data/processed/dataset_v2_metadata.json` et les notebooks.

| Notebook | État observé dans le workspace | Résultat ou portée |
|---|---|---|
| 1 · Exploration | 1/1 cellule de code exécutée | 240 tickets d’entraînement et 60 de test historique. |
| 2 · V1 | 1/1 | Régression logistique retenue, F1 macro de 0,4763 sur les 60 cas historiques. |
| 3 · Audit | 9/12 | 229 textes distincts. Les trois dernières cellules n’ont pas d’exécution enregistrée. |
| 4 · Sources publiques | 12/12 | Audit de 2 229 lignes Zenodo, 36 groupes communs aux partitions. |
| 5 · Triage | 13/13 | 3 996 tickets d’origine, sélection de 146 cas. |
| 6 · Corpus V2 | 13/13 | 375 candidats, 75 groupes harmonisés, 367 cas signalés pour relecture. |
| 7 · Comparaison ML | 9/9 | F1 macro moyen de 0,455 pour le SVM de catégorie sur le corpus candidat. |
| 8 · Calibration | 11/11 | F1 macro agrégé hors pli de 0,5672 pour le SVM linéaire et 0,5268 après calibration. Le seuil de 0,70 a été étudié. |
| 9 · Multi-LLM | 11/11 | Pilote et préparation documentés. La synthèse ci-dessous reprend la campagne réelle partielle. |
| 10 · Comparaison exploratoire | 6/6 | 108 cas synthétiques, 15 exclusions avant inférence, 93 paires V1/V2. |

Les compteurs et les scores des notebooks 1 à 8 proviennent des sorties conservées. Aucun entraînement n’a été relancé. Les ensembles, procédures et dénominateurs varient entre expériences.

## Notebook 9 · Campagne réelle partielle

Dernière tentative enregistrée le **24 décembre à 19 h 57 min 24 s** à Casablanca. Le journal contient 661 tentatives, aucune en cours. Les 17 tranches de campagne suivent le pilote. Les trois archives de reprise ont été vérifiées. Les 562 avis valides concordent avec les catégories exportées. Les métriques sont recalculées localement à partir des réponses enregistrées.

| Fournisseur | Valides | Manquants | Différés parmi les manquants |
|---|---:|---:|---:|
| Gemini 3.5 Flash-Lite | 362 | 13 | 13 |
| GPT-OSS 120B via Groq | 200 | 175 | 10 |
| Total | 562/750 | 188 | 23 |

La couverture des avis atteint **74,93 %**. Les **194 paires** couvrent **51,73 %** des tickets, dont 131 de Triage et 63 de SmartIT. Les 181 autres tickets manquent d’au moins un avis. Les 187 consensus de catégorie couvrent **49,87 % du corpus**. Parmi eux, 185 confirment le candidat et 2 proposent une autre catégorie. Quatre paires présentent un désaccord et trois une abstention ou ambiguïté. Un accord simultané sur « À arbitrer » explique les **188 accords bruts** pour 187 consensus métier.

| Dimension | Accords | Concordance | Kappa de Cohen |
|---|---:|---:|---:|
| Catégorie | 188/194 | 96,91 % | 0,9627 |
| Impact | 143/194 | 73,71 % | 0,5091 |
| Urgence | 132/194 | 68,04 % | 0,5509 |
| Priorité | 122/194 | 62,89 % | 0,4758 |
| Traduction | 126/131 | 96,18 % | 0,1537 |

Les catégories en consensus comprennent 42 Matériel, 36 Logiciels et applications, 32 Messagerie, 30 Impression, 26 Accès et mots de passe et 21 Réseau et VPN. Le contrôle ciblé prévoit 37 relectures échantillonnées et 12 arbitrages de catégorie. **Zéro validation humaine finale du corpus**. Les deux décisions de la base opérationnelle V2 appartiennent aux dossiers de support.

Le kappa mesure l’accord inter-modèles. Les biais communs et la surreprésentation de Triage limitent l’interprétation. Les avis manquants restent en attente. Les sources locales sont `outputs/notebook9_validation_assistee/cache_reel.sqlite3`, `complet_validation_reel/comparaison.csv`, `metriques.json` et `suivi_tranches.json`. La synthèse anonymisée est disponible dans `secours_preparer/synthese.json` et dans l’archive sous `resultats_scientifiques/notebook9/`.

## Évaluation exploratoire comparative V1/V2 sur 93 incidents synthétiques avec hypothèses de référence générées par IA

Le notebook 10 compare les mêmes 93 descriptions françaises aux hypothèses IA. Les 108 incidents initiaux comportaient 18 cas par catégorie. Les 15 exclusions motivées ont précédé l’inférence. Les 40 empreintes des sources et les 22 empreintes des résultats concordent. Les scores et la couverture ont été recalculés depuis `predictions.csv` sans réexécuter l’expérience.

| Mesure | V1 | V2 |
|---|---:|---:|
| Concordances | 44/93 | 63/93 |
| Accuracy | 47,31 % | 67,74 % |
| Précision macro | 0,5056 | 0,7008 |
| Rappel macro | 0,4773 | 0,6820 |
| F1 macro | 0,4811 | 0,6801 |
| Inférence médiane à chaud | 0,48 ms | 1,05 ms |

L’écart d’accuracy atteint **20,43 points** sur ce lot. V2 accepte 29 cas à 0,60, dont 27 accords et 2 divergences. À 0,70, elle accepte 18 cas, dont 17 accords et une divergence. V1 n’accepte aucun cas aux deux seuils. SYN-080 illustre une divergence à 72,29 % de confiance. Le calcul des 108 priorités concorde avec la matrice qui les a produites. Cette vérification porte sur la cohérence de la règle.

La rédaction synthétique, la sélection des scénarios et les hypothèses IA influencent ces mesures. Le test indépendant prévu pour 108 incidents humains reste vide. La comparaison ne permet pas de conclure à une amélioration scientifique définitive. Les pièces de référence sont `outputs/notebook10_evaluation_exploratoire/20261224T151348_215012Z/` et `resultats_scientifiques/notebook10/` dans la sauvegarde.

## Recette et disponibilité

**165 tests exécutés, 165 réussis, zéro échec, zéro erreur, zéro ignoré.** Durée mesurée par unittest de 81,811 s. Les sockets étaient limitées à la boucle locale. Les tests de prestataires utilisent des mocks, des réponses enregistrées et des fixtures. Ils couvrent notamment les erreurs 400, 429, 503, les délais, la confirmation, le repli et les anomalies Unicode. Le scénario U+0083 impose une correction avant analyse. Les tests de campagne restent simulés.

Les deux lanceurs ont été testés sous Windows. Chrome a rendu les trois espaces sur la boucle locale et une base isolée. Le cas VPN a produit **Réseau et VPN, 72,92 %, priorité Moyenne**. Cette formulation n’a donné aucune fiche. Le ticket a été créé, consulté, validé avec justification et résolu. Les quatre événements sont visibles dans l’historique et le tableau de bord reflète la résolution. Le texte court « Le VPN Windows affiche l'erreur 809 lors de la connexion. » a donné **53,68 %** et la fiche **NET-01** avec une similarité de 0,5001. Le conflit de port a été détecté. Le lancement fixe le thème clair pour garantir la lisibilité.

**Hors ligne** · Classification, recherche, priorité, saisie manuelle, validation, historique, tableau de bord. Les quatre services externes sont désactivés dans le processus de secours. **Avec Internet et configuration autorisée** · Second avis Gemini, génération d’assistance RAG, transcription Whisper et extraction Vision. Aucun nouvel appel externe pendant la stabilisation.

**Travaux reportés** · Validation humaine des 375 candidats, collecte et gel du test indépendant, comparaison scientifique appariée, évaluation des fiches, de la transcription et de la vision sur références humaines. Les supports de collecte sont préservés. Les résultats partiels de la campagne restent exploitables pour la relecture.

[Guide de démonstration](DEMONSTRATION_SOUTENANCE.md) · [Protocole humain](protocole_evaluation_finale.md) · [Guide métier](guide_validation_smartit_v2.md) · [Moteur ML](moteur_classification_v2.md) · [RAG](rag_v2.md) · [Installation et restauration](../README.md)
