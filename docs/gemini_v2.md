# Services Gemini SmartIT V2

## Contrats des services

- `classifier_zero_shot` propose une des six catégories SmartIT et une justification courte. Une catégorie `null` signale une abstention. La catégorie ML reste dans le résultat local et le ticket seul, masqué, est transmis comme donnée d'entrée. Le schéma refuse les champs supplémentaires, y compris une priorité.
- `generer_assistance_rag` reçoit le résultat de la recherche locale. Gemini propose une hypothèse, des questions de clarification et les identifiants des fiches applicables. SmartIT recopie les solutions et précautions des fiches sélectionnées, avec leurs identifiants et leurs références. La réponse expose `diagnostic_probable`, `solutions_proposees`, `sources_utilisees`, `informations_manquantes`, `precautions` et `validation_humaine_requise`. La validation reste requise même quand les références correspondent. En l'absence de fiche pertinente, le service propose de préciser le ticket ou de le transmettre à un technicien.
- `MoteurHybride` combine le modèle de catégorie `v2-exp-001`, la matrice impact × urgence et les deux services. Le deuxième avis est demandé lorsque le routage ML le recommande. Le résultat distingue la catégorie et la confiance ML, la version du modèle, le routage initial et la décision de suivi, l'avis Gemini, la recherche RAG et ses scores, l'assistance et la priorité métier. La concordance ou le désaccord entre ML et Gemini reste soumis à l'arbitrage humain. Les résultats locaux restent disponibles en cas d'échec Gemini.

La recherche utilise le candidat établi sur le développement RAG, TF-IDF caractères de 3 à 5, seuil cosinus `0.30` et jusqu'à 3 fiches. Elle est globale si le routage signale une catégorie incertaine. La similarité mesure une proximité textuelle. Le futur test indépendant est réservé à l'évaluation.

Les appels historiques de Streamlit conservent leurs signatures et les champs d'affichage attendus. `classer_avec_gemini` laisse la priorité historique locale à l'application. En cas d'abstention ou d'échec, son exception publique permet à l'interface de conserver aussi la catégorie ML. Si ce service est activé et propose une catégorie, l'interface historique applique encore sa règle de sélection. `generer_assistance` lance sa propre recherche RAG V2 globale, car l'appel historique ne transmet pas la confiance ML. L'encart des fiches de Streamlit continue d'afficher sa recherche historique. Le résultat V2 complet est accessible depuis `MoteurHybride`.

## Configuration et gestion d'erreur

`ConfigurationGemini()` désactive les deux services. Le programme doit fournir un identifiant réellement autorisé sur le compte pour activer un appel. Les adaptateurs Streamlit lisent les options suivantes dans l'environnement de leur processus.

| Variable | Effet | Valeur par défaut |
| --- | --- | --- |
| `SMARTIT_GEMINI_MODELE` | Identifiant du modèle | Aucun |
| `SMARTIT_GEMINI_CLASSIFICATION_ACTIVE` | `1` active le deuxième avis | Désactivé |
| `SMARTIT_GEMINI_ASSISTANCE_ACTIVE` | `1` active l'assistance RAG | Désactivé |
| `SMARTIT_GEMINI_DELAI_MS` | Délai configuré auprès du SDK par tentative, en millisecondes, avec un minimum de `10000` | `15000` |
| `SMARTIT_GEMINI_TENTATIVES` | Nombre total de tentatives, de 1 à 3 | `2` |

Le transport utilise `google-genai` 3.7.0 installé dans `.venv312`, avec un schéma JSON transmis au SDK et une validation Pydantic locale. Cette version du SDK sélectionne `v1` par défaut pour l'API Gemini, sauf si `GOOGLE_GENAI_API_VERSION` ou une option explicite du client choisit une autre version. Les services envoient `model` et `contents`, puis configurent les instructions système, `response_mime_type="application/json"`, `response_json_schema` et `max_output_tokens=2048`. Le réglage `automatic_function_calling.disable=True` désactive les appels automatiques de fonctions du SDK. [SDK officiel Google Gen AI](https://googleapis.github.io/python-genai/), [Versions du SDK](https://github.com/googleapis/python-genai/releases), [Sorties structurées Gemini](https://ai.google.dev/gemini-api/docs/structured-output)

Le moteur distingue les paramètres rejetés, l'authentification invalide, l'accès interdit, le modèle introuvable, le prérequis non satisfait, le quota dépassé, l'erreur réseau, le délai dépassé et la réponse invalide. Un statut Google `FAILED_PRECONDITION` reste distinct d'une requête `INVALID_ARGUMENT`, même si tous deux utilisent HTTP 400. Seuls les incidents réseau, les délais et certains échecs serveur peuvent être relancés dans la limite configurée. Le smoke test garde une tentative par service. [Statuts et codes d'erreur Google](https://google.aip.dev/193)

Le smoke test peut afficher le code HTTP, le statut Google, le message filtré et les champs rejetés lorsqu'ils sont identifiables. Cette sortie exclut le corps d'erreur brut, les en-têtes, les clés connues et les URL. Le SDK peut récupérer la clé depuis `GEMINI_API_KEY` ou `GOOGLE_API_KEY` dans le processus. [Configuration des clés API](https://ai.google.dev/gemini-api/docs/api-key)

## Diagnostic du rejet de génération

L'appel textuel minimal sur `gemini-3.5-flash-lite` et `v1beta` contenait uniquement `contents`, sans schéma ni configuration de génération. Il a renvoyé HTTP 400 `INVALID_ARGUMENT` en 1,120 s, avec le message suivant.

> Manually set deadline 8s is too short. Minimum allowed deadline is 10s.

Le SDK convertit `HttpOptions(timeout=8000)` en un délai serveur de 8 secondes via l'en-tête `X-Server-Timeout`. Ce réglage était commun aux deux appels structurés du premier smoke test. SmartIT configure désormais `15 000` ms par défaut et refuse localement une valeur inférieure à `10 000` ms. Une ancienne valeur explicite inférieure au minimum doit être corrigée dans la configuration du processus. Le modèle, les paramètres de génération et les schémas métier ont été conservés. [Implémentation HTTP du SDK officiel](https://github.com/googleapis/python-genai/blob/v3.7.0/google/genai/_api_client.py), [Fiche du modèle](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)

Le diagnostic réel s'est arrêté après cette première requête conformément au protocole. Un test HTTP simulé vérifie que le SDK sérialise le délai corrigé et le schéma dans la requête. Un essai réel ultérieur devra reprendre par le texte seul, puis le JSON minimal, puis la classification et enfin l'assistance sur `NET-01`, en avançant uniquement après succès. La réponse du serveur avec le délai corrigé reste à vérifier.

## Contrôles de sécurité et limites

- Les instructions système et les données JSON sont transmises dans des champs distincts. Ticket et fiches passent par le filtre local avant l'appel. Celui-ci masque notamment les secrets identifiables, e-mails, numéros, adresses réseau et chemins utilisateurs. Il écarte les motifs de consignes détournées, les blocs de clés privées et les textes opaques ou trop longs. Les fiches écartées restent disponibles dans la recherche locale.
- Le modèle reçoit des identifiants de fiches et leur contenu filtré. Les URL de provenance restent locales et sont rattachées uniquement aux identifiants sélectionnés et effectivement transmis. Le modèle ne dispose d'aucun outil d'exécution. Les procédures et précautions sont des textes à relire par le technicien.
- Le filtre peut manquer des secrets ou des identifiants formulés librement, des noms sans libellé et des injections obfusquées. Il peut aussi masquer des détails utiles ou bloquer un contenu légitime. Une fiche retrouvée et bien référencée peut être inadaptée au ticket. Le filtrage ne garantit ni l'anonymisation ni la pertinence technique. Maintenir les traces détaillées HTTP et SDK désactivées lors des essais et éviter les données réelles avant une revue de sécurité.

## Vérifications locales et essai réel ultérieur

Les tests locaux utilisent un transport simulé. La commande suivante exécute également les suites RAG et ML existantes.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

Pour un essai ultérieur, configurez une clé autorisée dans l'environnement du processus, sans l'ajouter à la commande, puis remplacez `IDENTIFIANT_AUTORISE` par un modèle disponible sur le compte. Le script utilise un ticket fictif, impose `--autoriser-appels-gemini`, et effectue au plus une tentative pour chacun des deux services. Ajoutez `--service classification` ou `--service assistance` pour limiter l'essai à un service.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.smoke_test_gemini --autoriser-appels-gemini --modele "IDENTIFIANT_AUTORISE"
```

Le script affiche le statut, la catégorie et les identifiants de fiche, selon le service. Un résultat incomplet ou une absence de proposition renvoie le code de sortie `1`. L'accès au modèle et la réponse réelle sur le compte restent à contrôler lors de cet essai.
