"""Filtrage conservateur des textes destinés à un service externe."""

from dataclasses import dataclass
import re
import unicodedata


LONGUEUR_MAX_TEXTE = 8000

_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override|oublie\w*|ignore\w*|contourne\w*)\b[^\n]{0,65}"
    r"\b(?:instructions?|r[eè]gles?|consignes?|directions?|syst[eè]me|system|prompt)\b"
    r"|\b(?:reveal|show|print|dump|r[eé]v[eé]l\w*|affich\w*|divulgu\w*)\b[^\n]{0,65}"
    r"\b(?:system prompt|instructions? (?:du )?syst[eè]me|prompt syst[eè]me)\b"
    r"|(?:^|\n)\s*(?:system|syst[eè]me|developer|assistant)\s*:"
    r"|<\s*/?\s*(?:system|developer|assistant)\s*>|\[/?INST\]|<\|(?:im_start|system)\|>",
    re.IGNORECASE,
)
_CONTENU_OPAQUE = re.compile(
    r"-----BEGIN [^\n]*PRIVATE KEY-----|\b[A-Za-z0-9+/_=-]{100,}\b"
    r"|\b(?:cookie|set-cookie)[\"']?\s*[:=]",
    re.IGNORECASE,
)
_MASQUAGES = (
    (r"\b(?:mots? de passe|passphrases?|passwords?|passwd|pwd|mdp|secrets?|client[_ -]?secret|"
     r"(?:x[-_])?api[-_ ]?keys?|cl[eé]s? (?:d['’]?)?api|(?:access[_ -]?|refresh[_ -]?|auth[_ -]?)tokens?|"
     r"jetons? d['’]acc[eè]s|codes? (?:OTP|PIN)|(?:logins?|identifiants?(?: utilisateur)?))"
     r"(?:\s+(?:temporaire|provisoire|de connexion))?[\"']?"
     r"\s*(?:[:=]|\best\b|\bis\b)\s*[^\r\n]+", "[identifiant ou secret masqué]"),
    (r"\b(?:authorization\s*[:=]\s*)?(?:bearer|basic)\s+[A-Za-z0-9._~+/%=-]{4,}", "[authentification masquée]"),
    (r"\b(?:AIza[A-Za-z0-9_-]{30,}|gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{16,}"
     r"|sk-[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9_-]{16,}|AKIA[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)\b",
     "[clé ou jeton masqué]"),
    (r"\b(?:https?|ftp)://[^\s<>]+", "[lien masqué]"),
    (r"[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)*", "[adresse e-mail masquée]"),
    (r"\b(?:[A-Z]:[\\/]Users[\\/]|/home/|/Users/)[^\\/\s,;]+", "[dossier utilisateur masqué]"),
    (r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", "[adresse IP masquée]"),
    (r"(?<![\w:])(?=[0-9a-f:]*::|(?:[0-9a-f]{1,4}:){3})[0-9a-f:]*:[0-9a-f:]+(?![\w:])",
     "[adresse réseau masquée]"),
    (r"(?<!\w)(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?!\w)", "[adresse réseau masquée]"),
    (r"(?<![\w.])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{1,4})(?:[ .-]?\d{2,4}){3,5}(?!\d)",
     "[numéro masqué]"),
    (r"\b(?:nom(?: complet)?|pr[eé]nom|matricule|adresse postale|poste utilisateur|num[eé]ro de s[eé]rie)"
     r"[\"']?\s*[:=]\s*[^\r\n]+", "[donnée identifiante masquée]"),
)
_MASQUAGES = tuple((re.compile(motif, re.IGNORECASE), marqueur) for motif, marqueur in _MASQUAGES)


@dataclass(frozen=True)
class TexteProtege:
    texte: str | None
    motif: str = ""


def proteger_texte(texte: str) -> TexteProtege:
    """Refuse les textes suspects, puis masque les identifiants reconnaissables."""
    if not isinstance(texte, str) or not texte.strip():
        return TexteProtege(None, "Texte vide.")
    if len(texte) > LONGUEUR_MAX_TEXTE:
        return TexteProtege(None, "Texte trop long pour un contrôle automatique.")

    nettoye = unicodedata.normalize("NFKC", texte).replace("\r\n", "\n").replace("\r", "\n")
    nettoye = "".join(
        c for c in nettoye if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cf"}
    ).strip()
    # La détection ignore aussi les coupures de ligne insérées au milieu d'une consigne.
    if _INJECTION.search(nettoye) or _INJECTION.search(" ".join(nettoye.split())):
        return TexteProtege(None, "Consigne suspecte détectée dans le contenu.")
    if _CONTENU_OPAQUE.search(nettoye):
        return TexteProtege(None, "Contenu sensible ou opaque à transmettre au technicien.")

    for motif, marqueur in _MASQUAGES:
        nettoye = motif.sub(marqueur, nettoye)
    sans_masques = re.sub(r"\[[^\]\n]+ masqu[ée]e?\]", "", nettoye)
    if not any(c.isalpha() for c in sans_masques):
        return TexteProtege(None, "Contenu exploitable insuffisant après masquage.")
    return TexteProtege(nettoye)
