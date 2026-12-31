# Guide de validation SmartIT Helpdesk AI

## Relire le corpus candidat

Ouvrir **tickets_relecture_simplifiee.csv** et répartir le travail par `group_id`. Les lignes d’un même scénario ou d’une même famille restent ensemble. Examiner l’impact et l’urgence **pour chaque variante**. Un même incident peut avoir des priorités différentes selon la personne touchée, le contournement et l’échéance.

1. Lire le corps du ticket et choisir la catégorie selon **l’action principale** demandée. Pour une traduction, vérifier le sens, les négations, l’impact, les échéances, les unités et les messages techniques dans le corps anglais. Les lignes marquées « Renforcée » passent en premier.
2. Coter l’impact et l’urgence à partir de faits présents dans le texte. Consigner un indice court pour chacun. Si un axe manque ou si des indications se contredisent, laisser la priorité finale vide, indiquer « À vérifier » et expliquer ce qui manque.
3. Comparer ensuite l’annotation source, l’étiquette candidate du notebook 6 et la proposition de ce notebook. Saisir la **décision humaine** dans les colonnes dédiées, avec le nom ou l’alias du relecteur. Signaler dans `groupage_valide` une famille qui doit être scindée ou rapprochée d’une autre. À quatre, deux personnes peuvent relire un cas difficile indépendamment, une troisième arbitrer et la quatrième coordonner le lot. Alterner les rôles.

| Catégorie | Critère de décision |
|---|---|
| Matériel | Appareil, écran, batterie ou périphérique physique. |
| Réseau et VPN | Connectivité, accès au réseau ou fonctionnement du VPN. |
| Accès et mots de passe | Identité, connexion, MFA ou droit à accorder ou révoquer. |
| Logiciels et applications | Installation, mise à jour, licence ou fonctionnement d’une application. |
| Messagerie | Envoi, réception, boîte, calendrier ou liste de diffusion. |
| Impression | Imprimante, file d’impression, consommables ou numérisation sur un multifonction. |

Un symptôme à la frontière de deux catégories peut rester « À arbitrer ». Par exemple, un droit d’envoyer au nom d’une boîte et un défaut de réception de cette boîte correspondent à des actions différentes.

## Matrice de priorité proposée

**Impact faible** · demande ou gêne mineure avec continuité explicite, ou contournement efficace. **Impact modéré** · activité ralentie ou personne bloquée, avec portée collective non établie. **Impact fort** · équipe, service ou activité essentielle effectivement bloqué selon le texte.

**Urgence faible** · intervention explicitement souple ou non urgente. **Urgence moyenne** · intervention demandée dans les prochains jours ou avant une échéance proche mais souple. **Urgence haute** · demande pour aujourd’hui, échéance immédiate annoncée ou intervention immédiate explicitement nécessaire. La date d’apparition, un mot alarmant et la gravité du symptôme seuls ne déterminent pas l’urgence.

| Impact ↓ / Urgence → | Faible | Moyenne | Haute |
|---|---|---|---|
| Faible | Basse | Basse | Moyenne |
| Modéré | Basse | Moyenne | Haute |
| Fort | Moyenne | Haute | Haute |

Si un axe est inconnu ou si les indices ne permettent pas de trancher, consigner « À vérifier ». Dans le corpus historique, comparer les formules générées à l’incident décrit par le scénario. Une formule de politesse pressante ne change pas à elle seule la priorité.

## Constituer le test indépendant

- Utiliser **test_independant_fr_modele.csv** pour environ 100 tickets originaux rédigés directement en français. Répartir la rédaction entre les quatre membres. Pendant la rédaction, ne consulter ni les scénarios d’entraînement ni les traductions du pilote. Couvrir naturellement les six catégories et varier les niveaux d’impact et d’urgence. Retirer toute donnée personnelle ou sensible.
- Transmettre à chaque annotateur uniquement les identifiants et les corps. Deux personnes différentes catégorisent et cotent chaque ticket séparément, sans lire les décisions de l’autre. Chacune consigne sa justification. Consolider les deux lectures après leur dépôt. Faire arbitrer le désaccord par un troisième membre, qui documente la décision. Garder les cas non résolus à vérifier.
- Figer la liste des identifiants, les textes et les décisions finales après arbitrage. À ce stade, vérifier les textes et familles communs avec le développement. Isoler tout doublon constaté. Garder le test hors du réglage des valeurs TF-IDF, des hyperparamètres et du choix du modèle. L’utiliser pour l’évaluation finale une fois le protocole fixé. Les 60 tickets historiques forment une référence secondaire distincte.
