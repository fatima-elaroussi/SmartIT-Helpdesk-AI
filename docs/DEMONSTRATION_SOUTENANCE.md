# SmartIT Helpdesk AI · Démonstration en quatre minutes

Utiliser le [mode hors ligne du README](../README.md) et vérifier les quatre badges « désactivé ». Noter les compteurs initiaux. Préparer le notebook 11 avec ses graphiques enregistrés. Utiliser uniquement des tickets fictifs.

## 0:00–1:15 · Déclarer l’incident

Dans **Déclaration d’incident → Texte**, coller exactement cette description.

> Depuis ce matin, je n'arrive plus à me connecter au VPN de mon entreprise. Windows affiche le code d'erreur 809. Ma connexion Internet fonctionne, mais je ne peux plus accéder aux applications internes.

Sélectionner **Impact faible** et **Urgence haute**, puis cocher **Je confirme cette description** et cliquer sur **Analyser le ticket**.

Résultat vérifié hors ligne avec ce texte exact et ces deux axes — **Réseau et VPN**, priorité **Moyenne**, confiance **62,0 %**. Les fiches NET-01 et NET-05 obtiennent respectivement **43,5 %** et **30,9 %** de similarité. Déplier NET-01. Le seuil de 60 % concerne le second avis de classification. Le seuil de 30 % concerne la recherche de fiches. Le technicien garde la décision finale.

## 1:15–2:45 · Décider et tracer

Cliquer sur **Créer le ticket**. Montrer le numéro et les résultats conservés. Ouvrir **Espace technicien**, rechercher ce numéro et déplier le diagnostic. Dans **Décision**, relire le brouillon, saisir un nom fictif, confirmer **Réseau et VPN** et **Moyenne**, puis justifier le choix. Cocher **Marquer comme résolu** et enregistrer. Le formulaire de changement de statut sert uniquement au suivi avant résolution.

Dans **Historique**, retrouver la décision et le changement de statut. Ouvrir **Tableau de bord**. Le total et le nombre de résolus ont augmenté chacun de un si personne d’autre n’a modifié la base. Montrer les trois graphiques, puis le volet avancé si le jury le demande.

## 2:45–4:15 · Montrer la recherche et le routage

Revenir à **Déclaration d’incident**, créer un nouveau brouillon si nécessaire, puis analyser la formulation courte ci-dessous. Elle a retourné **NET-01** avec une similarité de **0,5001**. La confiance de classification était de **53,68 %**, sous le seuil. Déplier la fiche pour montrer la procédure, les précautions et la référence. Le score documentaire mesure la proximité du texte avec une fiche.

> Le VPN Windows affiche l'erreur 809 lors de la connexion.

Autre exemple de relecture, sans fiche pertinente. La catégorie proposée était **Logiciels et applications**, avec **38,21 %** de confiance. Laisser les deux axes inconnus pour montrer « À vérifier ».

> Le PC se fige quand j’ouvre le portail de paie.

Expliquer que le second avis Gemini est optionnel et soumis à autorisation. Sans fournisseur, le technicien conserve la proposition locale et peut la corriger.

## Si la démonstration est interrompue

| Situation | Action |
|---|---|
| Internet, Gemini ou Groq indisponibles, quota épuisé | Continuer en mode Texte. La recherche locale, la priorité, la décision et l’historique fonctionnent hors ligne. Saisir manuellement une description audio ou image. |
| Port 8501 occupé | Ajouter `--port 8503` à la commande de lancement hors ligne puis ouvrir http://127.0.0.1:8503. |
| Navigateur fermé | Rouvrir l’adresse affichée par la console. |
| Streamlit ne démarre pas | Vérifier l’environnement Python et les ressources avec la commande de contrôle du README. Montrer les captures préparées et les graphiques enregistrés du notebook 11. |

**Fiche jour J** · Vérifier → lancer → coller le texte → faible / haute → confirmer → analyser → créer → technicien → décider → historique → tableau de bord → exemple NET-01. Terminer le serveur avec **Ctrl+C** dans sa console.
