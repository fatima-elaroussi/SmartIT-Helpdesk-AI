# SmartIT Helpdesk AI · Questions du jury

### 1. Quel problème résout SmartIT ?

Le support reçoit des descriptions hétérogènes. SmartIT aide à orienter le ticket, à établir sa priorité et à retrouver des procédures. Le technicien peut corriger la proposition et tracer sa décision.

### 2. Pourquoi TF-IDF ?

TF-IDF donne plus de poids aux termes qui distinguent les tickets. La régression logistique utilise des mots et des bigrammes. Le SVM exploite des fragments de 3 à 5 caractères, utiles face aux variations orthographiques.

### 3. Pourquoi un SVM plutôt qu’une régression logistique ?

Un SVM linéaire convient aux vecteurs textuels creux. Dans le notebook 8, son F1 macro agrégé hors pli atteint 0,5672 avant calibration, contre 0,5308 pour la logistique. Après calibration, le SVM atteint 0,5268. Le choix expérimental tient aussi au besoin de routage par confiance.

### 4. À quoi sert la calibration ?

Le SVM produit des marges. Une sigmoïde les transforme en probabilités estimées, à partir de prédictions hors pli. Les trois sous-plis respectent les groupes d’incidents. La calibration reste à évaluer sur des données indépendantes.

### 5. Pourquoi le seuil de 60 % ?

C’est le seuil opérationnel retenu pour le routage. Sur le développement, il accepte 88 cas sur 375, contre 33 à 70 %. Le seuil plus élevé réduit la couverture. Le notebook 10 illustre ce compromis sans sélectionner de seuil.

### 6. Quelle différence entre confiance et exactitude ?

La confiance est la probabilité estimée pour la classe proposée sur un ticket. L’exactitude mesure la proportion de décisions correctes selon une référence. SYN-080 diverge de l’hypothèse IA malgré une confiance de 72,29 %.

### 7. Pourquoi une architecture hybride ?

Le modèle local traite les descriptions sans réseau. Sous le seuil, l’application peut solliciter un deuxième avis avec autorisation. En cas d’indisponibilité, le technicien conserve la proposition locale et peut trancher.

### 8. Quel est le rôle de Gemini ?

Gemini peut proposer une catégorie de second avis, produire une assistance à partir des fiches retrouvées ou extraire des informations d’une image. Chaque usage a son propre contrôle d’activation et de consentement.

### 9. Que fait le RAG ?

Une recherche locale compare le ticket aux fiches avec un cosinus TF-IDF. Elle retient jusqu’à trois résultats au seuil de 0,30 et tient compte des passages contenant des codes connus. L’assistance générative peut ensuite s’appuyer sur ces fiches.

### 10. Comment limiter les hallucinations ?

Les réponses structurées sont contrôlées et leurs références doivent correspondre aux fiches transmises. Les sources restent visibles pour relecture. Une citation valide peut contenir une interprétation erronée. La vérification du contenu reste nécessaire.

### 11. Pourquoi Whisper ?

La transcription facilite la déclaration orale en français. Le service Groq héberge Whisper. La personne relit le texte avant analyse, particulièrement les acronymes et codes d’erreur. Le taux d’erreur de transcription reste à mesurer.

### 12. Comment fonctionne Gemini Vision ?

L’utilisateur contrôle et masque la capture avant envoi. Le système distingue la structure JSON, la qualité du texte et la confirmation. Un caractère de contrôle suspect comme U+0083 impose une correction manuelle.

### 13. Pourquoi SQLite ?

SQLite permet un fonctionnement local avec transactions et clés étrangères. Une création associe ticket, analyse et sources documentaires. Les décisions se conservent dans l’historique. Ce choix convient à un prototype sur un poste.

### 14. Comment limiter les fuites de données ?

Les versions d’un même incident restent ensemble dans les plis. Les transformations du modèle sont ajustées sur les données d’apprentissage de chaque pli. Le futur test humain doit rester hors des réglages et de la calibration.

### 15. Pourquoi grouper les incidents ?

Deux textes différents peuvent raconter la même panne. Une séparation aléatoire laisserait des variantes d’un incident dans l’apprentissage et la validation. Le corpus candidat contient 75 groupes pour 375 textes.

### 16. Pourquoi deux LLM pour l’annotation ?

Les modèles reçoivent séparément les descriptions anonymisées, sans les étiquettes candidates ni l’autre avis. Leurs divergences orientent les relectures. Un consensus peut reproduire un biais commun.

### 17. Que mesure le kappa de Cohen ?

Il rapporte l’accord observé à celui attendu par hasard selon les distributions marginales. Sur 194 paires, le kappa de catégorie vaut 0,9627. Il mesure l’accord inter-modèles et ne fournit aucune référence indépendante.

### 18. Quelle différence entre validation humaine et hypothèses synthétiques ?

Les hypothèses IA décrivent les scénarios générés. Le protocole humain prévoit des incidents nouveaux, deux lectures indépendantes et un arbitrage. Les 93 cas du notebook 10 sont synthétiques. Le jeu humain de 108 cas reste à constituer.

### 19. Que peut-on conclure de la comparaison sur les tickets humains ?

Sur 58 tickets communs, Gemini classe correctement 57 catégories, le routage hybride simulé 55 et le SVM 51. Pour la catégorie seule, le renfort aurait demandé 17 appels au lieu de 58. Pour les deux cibles, il en aurait demandé 53. Ce lot déjà consulté pendant le développement ne permet pas de conclure sur tous les futurs incidents.

### 20. Quelles limites et perspectives ?

La priorité dépend des indices d’impact et d’urgence. Un axe inconnu impose « À vérifier ». La validation du corpus, le test humain indépendant, l’évaluation de la pertinence documentaire et les mesures d’erreur audio et Vision sont les étapes suivantes.

**Sources** · [Modèle](moteur_classification_v2.md) · [Application](application_v2.md) · [Guide métier](guide_validation_smartit_v2.md) · [Protocole](protocole_evaluation_finale.md) · [Bilan](BILAN_FINAL_SMARTIT.md)
