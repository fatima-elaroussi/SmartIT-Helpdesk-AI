"""Instantané du conseil montré à la création, sans transport ni média."""
import json
import re
from urllib.parse import urlsplit

from .securite import proteger_texte
from .gemini_v2 import StatutGemini


def _texte(valeur):
    return (proteger_texte(valeur).texte or "") if valeur else ""


def _reference(url):
    try:
        lien = urlsplit(url)
        if (lien.scheme == "https" and lien.hostname and not lien.username
                and not lien.query and not lien.fragment):
            return url
    except (ValueError, TypeError):
        pass
    return ""


def brouillon(aide):
    lignes = ["Bonjour,", ""]
    if aide.get("diagnostic"):
        lignes.append(aide["diagnostic"])
    if aide.get("etapes"):
        lignes.append("Nous vous proposons les vérifications suivantes.")
        lignes.extend(f"{i}. {texte}" for i, texte in enumerate(aide["etapes"], 1))
        lignes.extend(aide["precautions"])
        lignes.append("\nSi le problème persiste, merci de nous indiquer le résultat de ces vérifications.")
    else:
        lignes.append("Votre demande nécessite un examen par le support informatique.")
        if not aide.get("questions"):
            lignes.append("Pouvez-vous préciser quand le problème survient et le message affiché ?")
    lignes.extend(aide.get("questions", []))
    lignes.extend(["", "Cordialement,", "Le support informatique."])
    texte = "\n".join(lignes)
    return texte if len(texte) <= 4000 else brouillon({})


def preparer(description, analyse):
    ia = analyse.assistance_proposee
    proposee = ia.statut == StatutGemini.PROPOSITION
    retenues = {s.kb_id for s in ia.solutions_proposees} if proposee else set()
    fiches = []
    for resultat in analyse.recherche_rag.fiches:
        f = resultat.fiche
        fiches.append(dict(titre=_texte(f.titre), id=f.kb_id, score=resultat.score,
                           solution=_texte(f.solution), precautions=_texte(f.precautions),
                           organisation=_texte(f.source_organisation), url=_reference(f.source_url),
                           retenue=f.kb_id in retenues))
    choix = [f for f in fiches if f["retenue"]]
    # Hors ligne, une seule fiche sert de piste. Ne pas mêler plusieurs procédures.
    pistes = choix or (fiches[:1] if ia.statut in (StatutGemini.DESACTIVE, StatutGemini.NON_CONFIGURE) else [])
    resume = " ".join(_texte(description).split())
    aide = dict(format="smartit-1", resume=resume[:317] + "…" if len(resume) > 320 else resume,
                diagnostic=_texte(ia.diagnostic_probable) if proposee else "",
                questions=[q for v in ia.informations_manquantes if (q := _texte(v))],
                fiches=fiches, etapes=[], precautions=[])
    for fiche in pistes:
        aide["etapes"].extend(re.split(r"(?<=[.!?])\s+(?=[A-ZÉÀ])", fiche["solution"]) if fiche["solution"] else [])
        if fiche["precautions"]:
            aide["precautions"].append(fiche["precautions"])
    aide["brouillon"] = brouillon(aide)
    return aide


def relire(valeur):
    try:
        aide = json.loads(valeur or "null")
    except (ValueError, TypeError, RecursionError):
        return None
    if isinstance(aide, dict) and "format" not in aide:
        # Ancien JSON V1. Ignorer les champs inconnus et les contenus non textuels.
        def champ(k):
            return _texte(aide[k]) if isinstance(aide.get(k), str) else ""

        brutes = aide.get("etapes")
        etapes = [_texte(v) for v in brutes if isinstance(v, str)] if isinstance(brutes, list) else []
        ancien = dict(resume=champ("resume"), diagnostic=champ("cause_probable"),
                      etapes=list(filter(None, etapes)), questions=[], precautions=[], fiches=[])
        if not (ancien["resume"] or ancien["diagnostic"] or ancien["etapes"]):
            return None
        ancien["brouillon"] = brouillon(ancien)
        return ancien
    if not isinstance(aide, dict) or aide.get("format") != "smartit-1":
        return None
    if not all(isinstance(aide.get(k), str) for k in ("resume", "diagnostic", "brouillon")):
        return None
    for k in ("etapes", "precautions", "questions"):
        if not isinstance(aide.get(k), list) or not all(isinstance(t, str) for t in aide[k]):
            return None
    if not isinstance(aide.get("fiches"), list):
        return None
    for f in aide["fiches"]:
        if not isinstance(f, dict) or not isinstance(f.get("score"), (float, int)):
            return None
        if not all(isinstance(f.get(k), str) for k in ("id", "titre", "solution", "precautions", "url", "organisation")):
            return None
        f["url"] = _reference(f["url"])
    return aide
