# Transcription audio SmartIT V2

## Configuration

Le module utilise le SDK Python officiel `groq==1.7.0`, déjà épinglé dans `requirements.txt`. PyAV `av==19.0.2` contrôle et décode le fichier dans `.venv312` sous Windows avec Python 3.12.7. La distribution utilisée fournit le décodeur sans installation séparée d'un exécutable FFmpeg. [SDK Groq](https://github.com/groq/groq-python), [Distribution PyAV 19.0.2](https://pypi.org/project/av/19.0.2/)

| Variable du processus | Usage | Valeur par défaut |
| --- | --- | --- |
| `SMARTIT_AUDIO_ACTIVE` | `1` active le service audio, indépendamment de Gemini | Désactivé |
| `SMARTIT_AUDIO_MODELE` | Identifiant du modèle Groq | `whisper-large-v3` |
| `SMARTIT_AUDIO_DELAI_MS` | Délai HTTP par tentative | `30000` |
| `GROQ_API_KEY` | Identifiant secret utilisé au moment de l'appel | Aucun |

Le service envoie une seule requête à `audio.transcriptions` avec `language="fr"`. Il renvoie le texte transcrit dans la langue du ticket. Un contexte fixe aide à orthographier les termes informatiques, les acronymes et les codes d'erreur. La relecture reste nécessaire, en particulier pour les suites de chiffres. [Documentation officielle de la transcription Groq](https://console.groq.com/docs/speech-to-text)

Le SDK reçoit le délai en secondes. Avec un délai numérique, HTTPX applique cette valeur aux phases de connexion, de lecture, d’écriture et d’attente d’une connexion disponible. Pour un essai contrôlé avec un délai plus long, définir `SMARTIT_AUDIO_DELAI_MS=60000` avant de lancer Streamlit. Le réglage par défaut reste 30 secondes. [Délais du SDK Groq](https://github.com/groq/groq-python#timeouts)

## Contrôle du fichier et consentement

`transcrire_audio` accepte des octets ou un flux binaire positionné au début du fichier. Il vérifie l'extension, la signature et le décodage de la piste. La limite est de **10 000 000 octets** avant décodage et **120 secondes** d'audio décodé. Le service écarte les fichiers vides, les anomalies détectables par le décodeur et les signaux dont le niveau RMS est inférieur à 32 sur l'échelle PCM 16 bits. Ce contrôle de niveau écarte le silence et le quasi-silence. Un son audible peut contenir du bruit sans parole.

La seule piste audio est convertie en WAV PCM mono, 16 kHz, en mémoire. L'envoi utilise le nom générique `ticket.wav`. Les métadonnées du conteneur initial restent locales. Le module ne crée aucun fichier temporaire ni journal contenant le fichier ou la clé. Le débogage détaillé du SDK Groq bloque l'envoi, car il peut inclure les données de requête. Les erreurs du fournisseur sont remplacées par des statuts et des messages publics.

En cas de délai local, le message indique la phase lorsque le SDK fournit la cause HTTPX. Les réponses HTTP affichent leur code et un motif public, notamment pour les délais signalés par le serveur, les refus d’authentification ou d’accès, les limites de débit et les échecs du service. La saisie manuelle reste disponible depuis le même formulaire.

L'interface doit afficher `AVIS_TRANSMISSION_AUDIO` avant de demander l'accord. L'activation du service ne vaut pas consentement. Le filtre s'applique au texte **après** la transcription et ne protège donc pas les données déjà prononcées dans un enregistrement envoyé à Groq. La gestion des données côté fournisseur relève de sa politique et des réglages du compte. [Gestion des données Groq](https://console.groq.com/docs/your-data)

## Utilisation par le moteur hybride

La première étape donne un `ResultatTranscription` avec son statut, le modèle, la durée de traitement, la durée audio, le texte initial et un message d'erreur éventuel. `StatutAudio.TRANSCRIT` permet de présenter le texte dans un champ modifiable. L'utilisateur confirme ensuite la version qu'il souhaite soumettre.

```python
from modules.audio import analyser_transcription, transcrire_audio
from modules.configuration import ConfigurationAudio

# accord_groq provient d'une action explicite après affichage de l'avis.
transcription = transcrire_audio(
    fichier, nom_fichier, ConfigurationAudio.depuis_environnement(),
    autorisation_externe=accord_groq,
)

# Appeler après relecture, avec la valeur du champ corrigé et la confirmation de l'utilisateur.
resultat = analyser_transcription(
    transcription, texte_corrige, moteur=moteur_hybride,
    confirmation_utilisateur=transcription_confirmee, impact=impact, urgence=urgence,
)
```

`AnalyseTranscription` conserve en mémoire le texte initial, le texte corrigé et l'analyse de `MoteurHybride`. Le moteur reçoit une copie masquée du texte corrigé. Si le filtre bloque le texte, le moteur poursuit l'analyse locale avec les services Gemini désactivés pour ce ticket. La transcription reste un contenu non fiable et aucune instruction qu'elle contient n'est exécutée. Le connecteur ne persiste aucun de ces textes. L'intégration de l'interface et de la persistance reste séparée.

## Vérification locale

Les tests génèrent des fichiers WAV, MP3 et M4A à partir d'une tonalité artificielle. Ils vérifient le décodage, les limites, le consentement, le contrat du SDK avec Groq simulé et le passage du texte corrigé au moteur local. Ils ne mesurent pas la qualité de reconnaissance de Whisper.

**À effectuer pendant l'intégration Streamlit** — Réaliser le smoke test réel de Whisper avec un court enregistrement fictif en français et un consentement explicite. Vérifier la transcription des termes informatiques et d'un code d'erreur prononcé, puis la correction avant analyse.

```powershell
.\.venv312\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```
