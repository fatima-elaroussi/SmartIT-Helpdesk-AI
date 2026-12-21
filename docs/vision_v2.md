# Gemini Vision SmartIT V2

## Configuration et préparation locale

Python 3.12.7, `google-genai==3.7.0` et `pillow==13.0.0` sont déjà installés dans `.venv312` et épinglés dans le projet. `gemini-3.5-flash-lite` est le modèle candidat. Google documente ses entrées image et ses sorties structurées. La disponibilité sur le compte pour ce flux reste à vérifier avec le smoke test. [Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [Entrées image Gemini](https://ai.google.dev/gemini-api/docs/image-understanding)

| Variable du processus | Usage | Valeur par défaut |
| --- | --- | --- |
| `SMARTIT_GEMINI_VISION_ACTIVE` | `1` active Vision indépendamment de la classification et de l'assistance | Désactivé |
| `SMARTIT_GEMINI_MODELE_VISION` | Identifiant du modèle Vision | `gemini-3.5-flash-lite` |
| `SMARTIT_GEMINI_DELAI_MS` | Délai HTTP Gemini par tentative, partagé avec les autres services | `15000` |
| `SMARTIT_GEMINI_TENTATIVES` | Limite de tentatives sur erreur transitoire | `2` |

`preparer_image` accepte des octets ou un flux binaire au début d'une capture **PNG, JPEG ou WEBP**. Pillow vérifie le format réel et décode les pixels. Les limites sont de **5 Mo** pour le fichier fourni et l'aperçu produit, **4096 pixels** par côté et **12 mégapixels** au total. Les images animées, les fichiers vides ou corrompus et les captures uniformes sont rejetés localement. Les alertes anti-décompression de Pillow interrompent la lecture. [Contrôles de taille et de décodage Pillow](https://pillow.readthedocs.io/en/stable/reference/Image.html)

La préparation applique l'orientation EXIF, compose la transparence sur un fond blanc et reconstruit une image RVB sans les métadonnées d'origine. Les masques sont des rectangles noirs opaques, donnés en pixels dans l'orientation de l'aperçu. Chaque `(x0, y0, x1, y1)` inclut le haut et la gauche et exclut le bas et la droite. Le PNG préserve le texte. Un JPEG est essayé si le PNG préparé dépasse 5 Mo. L'aperçu retourné correspond exactement aux octets transmis. Tout le traitement se fait en mémoire.

## Consentement et extraction

Afficher `AVIS_TRANSMISSION_VISION` avant de demander l'accord. L'utilisateur examine l'aperçu final et masque les mots de passe, e-mails, identifiants et autres données confidentielles visibles. La suppression des métadonnées et la vérification du format ne protègent pas les informations encore présentes dans les pixels. SmartIT fournit les masques manuels. La détection automatique de zones sensibles et l'OCR local restent hors de ce flux.

`analyser_image` exige l'activation de Vision, le consentement explicite et la confirmation de l'aperçu. Gemini reçoit les octets de l'image et des instructions système distinctes qui traitent les captures et leur texte comme des données non fiables. L'analyse utilise un schéma JSON strict et rend les erreurs sous forme de statuts publics. Le service écarte un message, un code ou un logiciel si sa mention est absente du texte visible retourné. [Sorties structurées Gemini](https://ai.google.dev/gemini-api/docs/structured-output)

La réponse sépare le texte visible, les messages et codes d'erreur, les logiciels ou systèmes nommés, les symptômes observés, la synthèse proposée, les informations manquantes et les incertitudes. Une image peu lisible peut conduire à une abstention avec une synthèse `null`. Les contrôles vérifient la cohérence entre les champs retournés. Ils ne confirment pas que Gemini a fidèlement lu les pixels, d'où la relecture des acronymes, des codes et des symptômes. Les instructions détectées dans le texte extrait bloquent les appels externes ultérieurs pour le ticket. Le filtrage textuel ne protège pas les pixels déjà transmis.

`codes_erreur` conserve les valeurs retournées et ancrées dans `texte_visible`. `codes_erreur_normalises` expose une vue de ces mêmes codes sans les libellés reconnus. Par exemple, `Erreur 809`, `Code 809` et `Error 809` donnent `809`. Les codes techniques comme `0x80070005`, `ERR_CONNECTION_RESET` et `E-1234` gardent leur forme complète.

Les contrôles Unicode inattendus, dont `U+0080`, sont signalés par leurs points de code, sans substituer de lettres au texte reçu. Les retours à la ligne restent autorisés. Si un caractère suspect reste dans le texte confirmé, l'analyse attend une correction. Le diagnostic peut signaler les caractères de contrôle même quand la réponse échoue au contrôle de cohérence.

## Branchement au moteur hybride

```python
from modules.configuration import ConfigurationGemini
from modules.vision import analyser_description_vision, analyser_image, preparer_image

# Présenter cet aperçu après application des rectangles, avant de demander les accords.
apercu = preparer_image(octets, nom_fichier, zones_masquees=rectangles)

extraction = analyser_image(
    apercu,
    ConfigurationGemini.depuis_environnement(),
    autorisation_externe=accord_gemini,
    confidentialite_verifiee=apercu_verifie,
)

# Le champ éditable contient la synthèse relue ou le texte de repli saisi par l'utilisateur.
analyse = analyser_description_vision(
    extraction, description_confirmee, moteur=moteur_hybride,
    confirmation_utilisateur=confirmation, impact=impact, urgence=urgence,
)
```

En cas d'échec local de préparation, afficher l'erreur `ErreurImage` et passer `None` comme extraction pour le repli manuel. Après une abstention ou une erreur Gemini, `saisie_manuelle_recommandee` indique le même parcours. La confirmation est requise dans les deux cas. L'analyse conserve séparément les observations et le texte confirmé. Le moteur reçoit une copie filtrée de la description, puis réutilise le ML, les règles métier et le RAG. Si le filtre bloque le texte ou une instruction extraite, le moteur poursuit localement avec les services Gemini de texte désactivés pour ce ticket.

## Vérifications locales et essai réel ultérieur

Les tests valident les formats, le masquage, le consentement, le JSON, le repli et l'intégration en simulant le client Gemini. La capture fictive Windows VPN 809 est générée en mémoire par le script. Le script impose une activation explicite et une seule tentative. Pour un essai ultérieur autorisé, configurer la clé Gemini dans le processus et utiliser un modèle accessible sur le compte.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
.\.venv312\Scripts\python.exe -B -X utf8 -m scripts.smoke_test_vision --autoriser-appel-vision --modele gemini-3.5-flash-lite
```

Le script dessine la capture avec une police TrueType et valide les codes normalisés, le texte accentué et le logiciel attendu. Il confirme ensuite la synthèse extraite dans le scénario de test, avec uniquement le ML local et le RAG. Le code de sortie `0` exige que tous ces contrôles réussissent, dont la catégorie `Réseau et VPN` et la récupération de `NET-01`.

Le smoke test sur la capture corrigée a reçu HTTP 200 et le code `809`. Le texte visible retourné contenait `U+0083` dans le corps JSON UTF-8 reçu du fournisseur, alors que le message d'erreur structuré contenait les accents corrects. Le contrôle de cohérence a rejeté cette réponse et le scénario s'est arrêté avant l'analyse locale. Le smoke test audio Whisper est reporté à l'intégration Streamlit et suivi dans [le guide audio](audio_v2.md).
