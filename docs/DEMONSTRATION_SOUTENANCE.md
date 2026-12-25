# SmartIT V2 · Démonstration de soutenance

**Durée prévue · 3 à 5 minutes.** Ouvrir `VERIFIER_SMARTIT.bat`, puis `LANCER_SMARTIT.bat`. Garder la console ouverte. Dans le navigateur, vérifier `v2-exp-001` et les quatre badges « désactivé ». Le mode de secours utilise `tickets_demo.db`, créée vide au premier lancement et conservée ensuite. Les dossiers de travail restent séparés.

## 0:00–1:15 · Déclarer l’incident

Dans **Déclaration d’incident → Texte**, coller exactement cette description.

> Depuis ce matin, je ne parviens plus à me connecter au VPN de l'entreprise. Une erreur 809 s'affiche et je ne peux pas accéder aux ressources internes.

Sélectionner **Impact faible** et **Urgence haute**, puis cocher **Je confirme cette description** et cliquer sur **Analyser le ticket**.

Le modèle local a proposé **Réseau et VPN**, avec une confiance de **72,92 %** affichée à 72,9 %. La priorité métier est **Moyenne**. Les axes sont les choix du scénario. Le score franchit 60 % mais le dossier reste « À valider ». Pour cette formulation, la recherche locale n’a retourné aucune fiche. Montrer ce résultat tel quel.

## 1:15–2:45 · Décider et tracer

Cliquer sur **Créer le ticket**, noter son numéro, puis ouvrir **Espace technicien**. Sélectionner le dossier correspondant. Dans **Analyses et sources**, retrouver la proposition. Dans **Décision**, renseigner un alias fictif comme `tech-demo`, choisir **Réseau et VPN** et **Moyenne**, puis écrire « Le tunnel VPN est indisponible. Essai de recette sur données fictives. » Cocher **Marquer comme résolu** et cliquer sur **Enregistrer la décision**. L’alias sert à tracer la décision, sans authentifier l’utilisateur.

Dans **Historique**, montrer l’analyse initiale, la décision et le changement de statut. Ouvrir **Tableau de bord**. Vérifier l’augmentation des totaux et des résolutions par rapport à l’état de départ.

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
| Port 8501 occupé | Depuis la racine, exécuter `.\LANCER_SMARTIT.bat --port 8502` puis ouvrir `http://127.0.0.1:8502`. |
| Navigateur fermé | Rouvrir l’adresse affichée par la console. |
| Streamlit ne démarre pas | Lancer `VERIFIER_SMARTIT.bat`. Vérifier Python 3.12, les dépendances et les ressources. Utiliser les captures de recette dans `soutenance/` et les graphiques du notebook 10 si la panne persiste. |

**Fiche jour J** · Vérifier → lancer → coller le texte → faible / haute → confirmer → analyser → créer → technicien → décider → historique → tableau de bord → exemple NET-01. Terminer le serveur avec **Ctrl+C** dans sa console.
