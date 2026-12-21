"""Essai manuel de Gemini Vision avec une capture VPN fictive créée en mémoire."""

import argparse
from io import BytesIO
import json
import unicodedata

from PIL import Image, ImageDraw, ImageFont

from modules.assistance_hybride import MoteurHybride
from modules.configuration import ConfigurationGemini, MODELE_VISION_DEFAUT
from modules.gemini_v2 import StatutGemini
from modules.vision import analyser_description_vision, analyser_image, preparer_image


_MESSAGE_TUNNEL = "Le tunnel VPN n'a pas pu être établi."


def _police_capture(taille: int) -> ImageFont.FreeTypeFont:
    for nom in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            continue
    raise OSError("Installer une police TrueType adaptée aux accents français pour créer la capture fictive.")


def creer_capture_fictive() -> bytes:
    """Dessine une fenêtre de test sans donnée personnelle."""
    with Image.new("RGB", (760, 330), "#eef2f5") as capture, BytesIO() as sortie:
        dessin = ImageDraw.Draw(capture)
        dessin.rounded_rectangle((32, 34, 728, 300), radius=14, fill="#ffffff", outline="#b3c3cf", width=2)
        dessin.text((62, 57), "VPN Windows · Capture fictive", fill="#26394a", font=_police_capture(22))
        dessin.line((62, 95, 697, 95), fill="#cbd5df", width=2)
        dessin.text((62, 120), "Erreur 809", fill="#a23030", font=_police_capture(36))
        dessin.text((62, 182), _MESSAGE_TUNNEL, fill="#26394a", font=_police_capture(23))
        capture.save(sortie, format="PNG")
        return sortie.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoriser-appel-vision", action="store_true", help="Autorise l'envoi de la capture fictive à Gemini.")
    parser.add_argument("--modele", default=MODELE_VISION_DEFAUT, help="Identifiant d’un modèle Vision accessible.")
    args = parser.parse_args(argv)
    if not args.autoriser_appel_vision:
        parser.error("--autoriser-appel-vision est requis pour envoyer la capture à Gemini.")
    if not args.modele.strip():
        parser.error("Un identifiant de modèle non vide est requis.")

    configuration = ConfigurationGemini(vision_active=True, modele_vision=args.modele, tentatives_max=1)
    image = preparer_image(creer_capture_fictive(), "vpn_809_fictif.png")
    resultat = analyser_image(image, configuration, autorisation_externe=True, confidentialite_verifiee=True)
    print(f"Vision {resultat.statut.value}.")
    print(resultat.message)
    observations = resultat.observations
    if resultat.statut != StatutGemini.PROPOSITION or observations is None or observations.description_synthetique is None:
        return 1
    print(f"Codes bruts : {json.dumps(observations.codes_erreur, ensure_ascii=True)}")
    print(f"Codes normalisés : {json.dumps(observations.codes_erreur_normalises, ensure_ascii=True)}")
    if resultat.saisie_manuelle_recommandee or resultat.motif_blocage_externe:
        return 1
    visible = unicodedata.normalize("NFC", observations.texte_visible).casefold().replace("’", "'")
    visible = " ".join(visible.split())
    logiciels = {logiciel.casefold().strip() for logiciel in observations.logiciels_systemes}
    if (
        set(observations.codes_erreur_normalises) != {"809"}
        or not ("vpn windows" in logiciels or {"windows", "vpn"} <= logiciels)
        or "erreur 809" not in visible or _MESSAGE_TUNNEL[:-1].casefold() not in visible
    ):
        print("L'extraction ne correspond pas entièrement à la capture VPN fictive.")
        return 1

    moteur_local = MoteurHybride(configuration_gemini=ConfigurationGemini())
    analyse = analyser_description_vision(
        resultat, observations.description_synthetique, moteur=moteur_local, confirmation_utilisateur=True,
    )
    classement = analyse.analyse.classification
    fiches = [f.fiche.kb_id for f in analyse.analyse.recherche_rag.fiches]
    print(f"Catégorie ML : {classement.categorie_ml}, confiance : {classement.confiance_ml}.")
    print(f"Fiches RAG : {', '.join(fiches)}.")
    ok = (
        classement.categorie_ml == "Réseau et VPN" and classement.confiance_ml is not None
        and 0 <= classement.confiance_ml <= 1 and "NET-01" in fiches
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
