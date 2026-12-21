# Base de connaissances et recherche RAG SmartIT V2

## Données et provenance

**base_solutions_v2.csv** contient 56 fiches, avec 9 fiches pour chacune des catégories Matériel, Réseau et VPN, Accès et mots de passe, Logiciels et applications et 10 pour chacune des catégories Messagerie et Impression. La colonne `ligne_historique` identifie la ligne de données, hors en-tête, du CSV historique auquel se rattache chacune des 18 fiches reprises. Le libellé **Proposition IA à relire** reste présent pour chaque fiche.

Les sources, la date de consultation et le mode de vérification figurent dans le CSV. Le 11 décembre 2026, le contenu des pages Microsoft, Cisco, Mozilla et Google a été consulté sur leurs sites officiels. Six références HP ont été vérifiées dans le contenu indexé des fiches officielles, l’accès HTTP direct ayant expiré. La base indique ce mode de vérification. Les étapes reprises restent limitées au périmètre du modèle indiqué par la source. Par exemple, la fiche LaserJet sur le bourrage cible la série 3001–3008. [Consigne HP sur le bourrage de cette série](https://support.hp.com/us-en/document/ish_5881516-5881560-16)

Pour une nouvelle version, attribuer un identifiant stable à chaque sujet, vérifier les étapes et précautions dans une documentation du fabricant, et renseigner l’URL, l’organisation et la date. Garder le statut de relecture jusqu’à la validation réelle de la fiche.

## Utiliser la recherche

L’index TF-IDF porte sur le titre, la description du problème, les symptômes et les mots-clés. Il peut être réutilisé pour plusieurs requêtes. Le point d’entrée local recharge le fichier si sa date de modification ou sa taille change. Les résultats sont triés par cosinus décroissant et contiennent la solution, les précautions, le statut, l’identifiant et la provenance. Le cosinus mesure une proximité textuelle.

```python
from modules.similarite import rechercher_fiches

resultat = rechercher_fiches(
    "Le VPN Windows affiche l'erreur 809",
    representation="caracteres",
    top_k=3,
    seuil_min=0.30,
    categorie="Réseau et VPN",
    categorie_certaine=True,
)
print(resultat.en_dict())
```

Fournir `categorie_certaine=False` lorsque le routage de classification demande un deuxième avis. La recherche s’effectue alors dans toutes les catégories. Une fiche de score nul ou inférieur au seuil est écartée. Une requête vide, une base vide, une base indisponible et l’absence de fiche pertinente ont des états distincts. L’interface actuelle conserve l’entrée historique `trouver_similaires`.

Le moteur hybride V2 utilise aussi `contextualiser_codes=True`. Lorsqu’un passage du ticket et une fiche mentionnent explicitement le même code d’erreur entier, le moteur compare la fiche au passage avec le même index. Il retient la plus grande similarité cosinus entre le ticket complet et les passages concernés. Le seuil de `0.30`, le filtrage par catégorie et `top_k=3` restent identiques. Le résultat indique si le score provient du passage. L’évaluation historique du RAG textuel conserve l’option désactivée pour que ses mesures restent reproductibles.

Sur le ticket long signalé pour le VPN Windows, le texte complet donnait `0.308532` à `NET-05`, surtout sur les n-grammes de « Internet », et `0.292753` à `NET-01`. Le passage sur le code d’erreur `809` donne `0.435151` à `NET-01`, qui passe en tête. `NET-05` conserve son score textuel de `0.308532`. La proximité textuelle seule ne vérifie pas qu’une fiche correspond à l’état réel de la connexion.

## Vérifier et reproduire

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.evaluer_rag
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

**requetes_rag_dev.csv** contient 36 tickets fictifs. Les textes et les jugements de pertinence sont proposés par IA et à relire. Sur les 18 thèmes communs, on projette les jugements sur les mêmes identifiants de fiche pour comparer les moteurs. Sur l’ensemble V2, on utilise les jugements complets. Precision@3, Recall@3 et MRR@3 sont calculés pour les requêtes ayant au moins une fiche jugée pertinente. Le dénominateur de Precision@3 est trois. Le taux de faux retours est mesuré parmi les requêtes dont l’ensemble pertinent est vide.

| Périmètre et représentation | Seuil | Precision@3 | Recall@3 | MRR@3 | Sans résultat | Faux retours sans fiche |
|---|---:|---:|---:|---:|---:|---:|
| 18 communes, historique | — | 0,286 | 0,857 | 0,802 | 0,0 % | 15/15 |
| 18 communes, V2 mots | 0,30 | 0,270 | 0,810 | 0,810 | 44,4 % | 1/15 |
| 18 communes, V2 caractères | 0,30 | 0,333 | 1,000 | 0,976 | 38,9 % | 1/15 |
| V2 complète, mots | 0,20 | 0,345 | 0,911 | 0,911 | 27,8 % | 0/8 |
| V2 complète, caractères | 0,30 | 0,345 | 0,929 | 0,964 | 25,0 % | 0/8 |

Le script compare plusieurs seuils de 0 à 0,50. Il retient à titre de **proposition de développement** les configurations qui conservent au moins 80 % du meilleur rappel observé, minimise les faux retours, puis privilégie le rappel et le rang du premier bon résultat. Le candidat est **TF-IDF caractères 3 à 5, seuil 0,30 et top_k 3**. La comparaison à périmètre commun mesure l’effet conjoint de la représentation, des champs indexés et du seuil. La base complète ajoute aussi de nouveaux sujets.

Ces résultats décrivent le jeu de développement construit avec la base. Au seuil de 0,30, la requête sur les déconnexions Wi-Fi (DEV-06) reste sans résultat, et DEV-25 et DEV-28 récupèrent une seule de leurs deux fiches pertinentes. Il faudra des jugements humains et des tickets rédigés indépendamment avant toute décision de mise en service.
