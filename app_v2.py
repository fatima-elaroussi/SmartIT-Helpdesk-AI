"""Interface Streamlit SmartIT V2, distincte du prototype V1."""

from datetime import datetime
from hashlib import sha256
from html import escape
from os import getenv
from pathlib import Path
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from modules.application_v2 import analyser_declaration, cle_gemini_disponible
from modules.audio import AVIS_TRANSMISSION_AUDIO, TAILLE_MAX_AUDIO_OCTETS, StatutAudio, transcrire_audio
from modules.base_v2 import BaseTicketsV2, STATUTS
from modules.classification import description_suffisante
from modules.configuration import CATEGORIES, RACINE_PROJET, VERSION_EXPERIMENTALE, ConfigurationAudio, ConfigurationGemini
from modules.gemini_v2 import StatutGemini
from modules.priorite import MATRICE_PRIORITE, PRIORITES
from modules.tableau_de_bord_v2 import afficher_dashboard
from modules.vision import (
    AVIS_TRANSMISSION_VISION, TAILLE_MAX_IMAGE_OCTETS, ErreurImage, QualiteTexteVision,
    afficher_unicode_vision, analyser_image, caracteres_unicode_suspects, indices_encodage_suspect, preparer_image,
)


_ESPACES = ("Déclaration d’incident", "Espace technicien", "Tableau de bord")
_MODALITES = {"texte": "Texte", "audio": "Audio", "image": "Image", None: "Inconnue"}
_ICONE_ESPACE = dict(zip(_ESPACES, ("add_circle", "support_agent", "monitoring")))
_DESCRIPTION_ESPACE = dict(zip(_ESPACES, (
    "Décrivez le problème et consultez l’analyse avant de créer votre ticket.",
    "Consultez les dossiers, justifiez vos décisions et suivez les incidents jusqu’à la résolution.",
    "Suivez les volumes, la résolution des incidents et l’utilisation de l’intelligence artificielle.",
)))
_FUSEAU = ZoneInfo("Africa/Casablanca")
_EVENEMENTS = {
    "importe_v1": "Dossier historique importé",
    "cree": "Ticket créé",
    "analyse_enregistree": "Analyse enregistrée",
    "sources_enregistrees": "Sources documentaires enregistrées",
    "decision_humaine": "Décision humaine enregistrée",
    "statut_modifie": "Statut modifié",
}
_STATUTS_TECHNIQUES = {
    "proposition": "Proposition", "abstention": "Abstention", "desactive": "Désactivé",
    "non_configure": "Non configuré", "contenu_non_transmissible": "Contenu non transmissible",
    "sans_fiche_pertinente": "Aucune fiche pertinente", "reponse_invalide": "Réponse invalide",
    "indisponible": "Indisponible", "delai_depasse": "Délai dépassé", "quota_depasse": "Quota dépassé",
    "acces_refuse": "Accès refusé", "requete_invalide": "Requête invalide",
    "authentification_invalide": "Authentification invalide", "modele_indisponible": "Modèle indisponible",
    "prerequis_non_satisfait": "Prérequis non satisfait", "erreur_reseau": "Erreur réseau",
}


def _pourcentage(valeur):
    return f"{valeur:.1%}" if valeur is not None else "—"


def _libelle(valeur):
    return str(valeur) if valeur is not None and valeur != "" else "Non renseigné"


def _statut_couleur(statut):
    return {"Nouveau": "blue", "En cours": "orange", "Résolu": "green"}.get(statut, "gray")


def _date_affichee(valeur):
    if not valeur:
        return "Date indisponible"
    try:
        date = datetime.fromisoformat(valeur)
    except ValueError:
        return f"{valeur} · format historique"
    if len(valeur) == 10:
        return f"{date:%d/%m/%Y} · heure non enregistrée"
    if date.tzinfo is None:
        return f"{date:%d/%m/%Y à %H:%M} · fuseau non enregistré"
    locale = date.astimezone(_FUSEAU)
    decalage = locale.strftime("%z")
    return f"{locale:%d/%m/%Y à %H:%M} UTC{decalage[:3]}:{decalage[3:]}"


def _priorite_couleur(priorite):
    return {"Haute": "red", "Moyenne": "orange", "Basse": "blue", "À vérifier": "orange"}.get(priorite, "gray")


def _statut_technique(valeur):
    return _STATUTS_TECHNIQUES.get(valeur, _libelle(valeur))


def _etapes(emplacement, active):
    etapes = []
    for n, titre in enumerate(("Déclaration", "Confirmation", "Analyse intelligente", "Création du ticket"), 1):
        attribut = ' aria-current="step"' if n == active else ' class="smartit-etape-ok"' if n < active else ""
        etapes.append(f'<li{attribut}><span class="smartit-etape-numero" aria-hidden="true">{n}</span>{titre}</li>')
    emplacement.html('<ol class="smartit-parcours" aria-label="Étapes de déclaration">' + "".join(etapes) + "</ol>")


def _effacer_media(prefixe):
    for suffixe in ("media", "zones", "extraction", "texte", "saisie"):
        st.session_state.pop(f"{prefixe}_{suffixe}", None)
    st.session_state.pop("analyse_active", None)


def _retrait_media(prefixe, widget):
    if st.session_state.get(widget) is None:
        _effacer_media(prefixe)


def _nouveau_brouillon():
    numero = st.session_state.get("numero_brouillon", 0)
    for cle in list(st.session_state):
        if cle.startswith(f"b{numero}_") or cle in {"analyse_active", "ticket_cree"}:
            del st.session_state[cle]
    st.session_state["numero_brouillon"] = numero + 1


def _lire_media(fichier, limite, prefixe):
    if fichier is None:
        return None
    if fichier.size > limite:
        signature = (fichier.name, f"taille:{fichier.size}")
        if st.session_state.get(f"{prefixe}_media") != signature:
            _effacer_media(prefixe)
            st.session_state[f"{prefixe}_media"] = signature
        st.error(f"Le fichier dépasse {limite // 1_000_000} Mo. La saisie manuelle reste disponible.")
        return None
    octets = fichier.getvalue()
    signature = (fichier.name, sha256(octets).hexdigest())
    if st.session_state.get(f"{prefixe}_media") != signature:
        _effacer_media(prefixe)
        st.session_state[f"{prefixe}_media"] = signature
    return octets, signature[1]


def _texte_propose(prefixe, texte):
    st.session_state[f"{prefixe}_texte"] = texte
    st.session_state[f"{prefixe}_saisie"] = texte
    st.session_state.pop("analyse_active", None)


def _audio(prefixe, config, disponible):
    source = st.radio("Source audio", ("Microphone", "Fichier audio"), horizontal=True, key=f"{prefixe}_source")
    widget = f"{prefixe}_{source}"
    if source == "Microphone":
        fichier = st.audio_input("Enregistrer une description", key=widget, on_change=_retrait_media, args=(prefixe, widget))
    else:
        fichier = st.file_uploader("Importer un fichier audio", type=("wav", "mp3", "m4a"), max_upload_size=10,
                                   key=widget, on_change=_retrait_media, args=(prefixe, widget))
    st.caption("WAV, MP3 ou M4A · 10 Mo · 120 secondes au maximum.")
    media = _lire_media(fichier, TAILLE_MAX_AUDIO_OCTETS, prefixe)
    if media is not None:
        contenu, empreinte = media
        st.caption(AVIS_TRANSMISSION_AUDIO)
        accord = st.checkbox("J’autorise l’envoi de cet enregistrement à Groq", key=f"{prefixe}_accord_{empreinte}", disabled=not disponible)
        if st.button("Transcrire avec Groq", key=f"{prefixe}_transcrire", disabled=not (disponible and accord)):
            with st.spinner("Transcription en cours…"):
                resultat = transcrire_audio(contenu, fichier.name, config, autorisation_externe=True)
            st.session_state[f"{prefixe}_extraction"] = resultat
            if resultat.statut == StatutAudio.TRANSCRIT:
                _texte_propose(prefixe, resultat.texte_transcrit or "")
    resultat = st.session_state.get(f"{prefixe}_extraction")
    if resultat is not None:
        if resultat.statut == StatutAudio.TRANSCRIT:
            st.success("Transcription disponible. Vérifiez le texte et les codes d’erreur avant de confirmer.")
            with st.expander("Transcription initiale"):
                st.text(resultat.texte_transcrit)
        else:
            st.warning(f"{resultat.erreur} Vous pouvez saisir la description manuellement.")
    elif not disponible:
        st.caption("Groq est indisponible pour cette session. La déclaration manuelle est accessible ci-dessous.")
    return resultat


def _zones_image(prefixe, apercu):
    cle = f"{prefixe}_zones"
    zones = st.session_state.get(cle, ())
    with st.expander("Masquer les données visibles"):
        st.caption("Coordonnées en pixels sur l’aperçu orienté, origine en haut à gauche.")
        if zones:
            st.caption(f"{len(zones)} zone(s) masquée(s).")
        with st.form(f"{prefixe}_masque"):
            col1, col2, col3, col4 = st.columns(4)
            x0 = col1.number_input("Gauche", 0, apercu.largeur - 1, 0)
            y0 = col2.number_input("Haut", 0, apercu.hauteur - 1, 0)
            x1 = col3.number_input("Droite", 1, apercu.largeur, min(120, apercu.largeur))
            y1 = col4.number_input("Bas", 1, apercu.hauteur, min(48, apercu.hauteur))
            ajouter = st.form_submit_button("Appliquer le masque")
        if ajouter and (x0 >= x1 or y0 >= y1):
            st.error("La droite et le bas doivent être après la gauche et le haut.")
        elif ajouter:
            zones = (*zones, (x0, y0, x1, y1))
        if zones and st.button("Retirer tous les masques", key=f"{prefixe}_sans_masque"):
            zones = ()
    if zones != st.session_state.get(cle, ()):
        st.session_state.pop(f"{prefixe}_extraction", None)
        _texte_propose(prefixe, "")
        st.session_state[cle] = zones
    return zones


def _informations_vision(resultat):
    observations = resultat.observations
    structure = {True: "Valide", False: "Invalide", None: "Non évaluée"}[resultat.json_structure_valide]
    qualite = {
        QualiteTexteVision.NON_EVALUEE: "Non évaluée",
        QualiteTexteVision.A_RELIRE: "Aucune anomalie Unicode ou d’encodage détectée, à relire",
        QualiteTexteVision.CORRECTION_REQUISE: "Correction manuelle obligatoire",
    }[resultat.qualite_texte]
    st.caption(f"Structure JSON · {structure}")
    if resultat.json_structure_valide and observations is None:
        st.caption("Cohérence des observations · Rejetée")
    st.caption(f"Qualité du texte · {qualite}")
    if resultat.validation_humaine_requise:
        st.caption("Validation humaine · Confirmation requise après relecture de la capture.")
    if resultat.correction_manuelle_obligatoire:
        st.warning(resultat.message)
    if observations is None:
        if not resultat.correction_manuelle_obligatoire:
            st.warning(resultat.message)
        if resultat.extraction_brute_non_validee:
            with st.expander("Réponse brute rejetée · relecture uniquement"):
                st.code(afficher_unicode_vision(resultat.extraction_brute_non_validee), language="json")
        return
    if not resultat.correction_manuelle_obligatoire:
        st.info(resultat.message)
    with st.expander("Informations extraites de la capture"):
        st.text(afficher_unicode_vision(observations.texte_visible))
        for titre, valeurs in (
            ("Messages d’erreur", observations.messages_erreur),
            ("Codes normalisés", observations.codes_erreur_normalises),
            ("Logiciels et systèmes", observations.logiciels_systemes),
            ("Symptômes observables", observations.symptomes_observables),
            ("Informations manquantes", observations.informations_manquantes),
            ("Incertitudes", observations.incertitudes),
        ):
            if valeurs:
                st.text(afficher_unicode_vision(f"{titre} — {' · '.join(valeurs)}"))
        if resultat.correction_manuelle_obligatoire and observations.description_synthetique:
            st.text("Synthèse initiale · relecture uniquement")
            st.text(afficher_unicode_vision(observations.description_synthetique))


def _image(prefixe, config, disponible):
    widget = f"{prefixe}_fichier"
    fichier = st.file_uploader("Importer une capture", type=("png", "jpg", "jpeg", "webp"), max_upload_size=5,
                               key=widget, on_change=_retrait_media, args=(prefixe, widget))
    media = _lire_media(fichier, TAILLE_MAX_IMAGE_OCTETS, prefixe)
    if media is not None:
        contenu, _ = media
        try:
            initiale = preparer_image(contenu, fichier.name)
            zones = _zones_image(prefixe, initiale)
            apercu = preparer_image(contenu, fichier.name, zones_masquees=zones) if zones else initiale
        except ErreurImage as exc:
            st.warning(f"{exc} La saisie manuelle reste disponible.")
        else:
            st.image(apercu.donnees, caption="Aperçu exact après masquage", width="stretch")
            revision = sha256(apercu.donnees).hexdigest()
            verifie = st.checkbox("J’ai vérifié cet aperçu et masqué les données sensibles.", key=f"{prefixe}_relu_{revision}")
            st.caption(AVIS_TRANSMISSION_VISION)
            accord = st.checkbox("J’autorise l’envoi de cet aperçu à Gemini", key=f"{prefixe}_accord_{revision}", disabled=not disponible)
            if st.button("Analyser la capture", key=f"{prefixe}_vision", disabled=not (disponible and verifie and accord)):
                with st.spinner("Extraction de la capture…"):
                    resultat = analyser_image(apercu, config, autorisation_externe=True, confidentialite_verifiee=True)
                st.session_state[f"{prefixe}_extraction"] = resultat
                if resultat.correction_manuelle_obligatoire:
                    _texte_propose(prefixe, "")
                elif not resultat.saisie_manuelle_recommandee and resultat.observations:
                    _texte_propose(prefixe, resultat.observations.description_synthetique or "")
    resultat = st.session_state.get(f"{prefixe}_extraction")
    if resultat is not None:
        _informations_vision(resultat)
    elif not disponible:
        st.caption("Gemini Vision est indisponible pour cette session. Décrivez l’incident manuellement.")
    return resultat


def _afficher_assistance_gemini(resultat):
    aide = resultat.analyse.assistance_proposee
    with st.container(border=True, key="carte_assistance_gemini"):
        st.subheader("Assistance Gemini avec RAG", anchor=False)
        proposee = aide.statut == StatutGemini.PROPOSITION
        motif = getattr(resultat, "motif_blocage_assistance", None)
        etat = _statut_technique(aide.statut.value)
        code_http = getattr(aide, "code_http", None)
        if code_http is not None:
            etat = f"{etat} · HTTP {code_http}"
        st.badge(etat, color="green" if proposee else "orange")
        if proposee:
            st.markdown("**Diagnostic probable**")
            st.text(aide.diagnostic_probable or "Gemini n’a pas formulé d’hypothèse de diagnostic.")
            if aide.solutions_proposees:
                st.markdown("**Solutions documentées retenues**")
                for solution in aide.solutions_proposees:
                    st.text(f"{solution.kb_id} — {solution.solution}")
        else:
            st.info(motif or aide.message or etat)
        if aide.informations_manquantes and aide.statut not in {StatutGemini.DESACTIVE, StatutGemini.NON_CONFIGURE}:
            st.markdown("**Informations manquantes**")
            st.text("\n".join(f"• {question}" for question in aide.informations_manquantes))
        if aide.precautions:
            st.markdown("**Précautions**")
            for precaution in aide.precautions:
                st.text(f"{precaution.kb_id} — {precaution.texte}")
        st.markdown("**Références utilisées par Gemini**")
        if not aide.sources_utilisees:
            st.caption("Aucune référence utilisée par Gemini.")
        for source in aide.sources_utilisees:
            st.link_button(f"{source.kb_id} · {source.source_organisation}", source.source_url)
        if proposee and aide.validation_humaine_requise:
            st.caption(f"Validation humaine requise. {aide.message}")


def _resultat_analyse(resultat):
    analyse = resultat.analyse
    c = analyse.classification
    st.subheader("Résultat de l’analyse", anchor=False)
    with st.container(key="resultats_analyse"):
        g1, g2, g3 = st.columns((1.6, 1.15, 1))
        g1.metric("Catégorie ML", c.categorie_ml or "Indisponible", border=True)
        with g2, st.container(border=True, key="carte_confiance"):
            st.metric("Confiance ML", _pourcentage(c.confiance_ml))
            if c.confiance_ml is not None:
                score, seuil = c.confiance_ml * 100, c.seuil_utilise * 100
                st.html(f'<div class="smartit-confiance"><div class="smartit-confiance-piste" '
                        f'role="meter" aria-label="Confiance de la classification" aria-valuemin="0" '
                        f'aria-valuemax="100" aria-valuenow="{score:.2f}">'
                        f'<span style="width:{score:.2f}%"></span><i style="left:{seuil:.2f}%"></i></div>'
                        f'<small>Repère du seuil · {_pourcentage(c.seuil_utilise)}</small></div>')
        priorite = {"Haute": "haute", "Moyenne": "moyenne", "Basse": "basse"}.get(c.priorite_metier, "a_verifier")
        with g3, st.container(key=f"priorite_{priorite}"):
            st.metric("Priorité métier", c.priorite_metier, border=True)
    modele = f"Modèle chargé {c.version_modele}" if c.version_modele else "Modèle non chargé"
    st.caption(f"{modele} · Seuil {_pourcentage(c.seuil_utilise)} · Routage : {c.decision_routage.value}")
    if c.categorie_ml is None:
        st.error(f"Classification locale indisponible. {c.motif_routage}")
        st.caption("Vérifiez les fichiers du modèle et l’environnement .venv312. La priorité métier et le RAG restent disponibles.")
    elif c.confiance_ml is not None and c.confiance_ml < c.seuil_utilise:
        st.info("La confiance ML est sous le seuil. La catégorie suggérée demande une relecture.")
    if c.priorite_metier == "À vérifier":
        st.caption("La priorité dépend de l’impact et de l’urgence. Vérifiez les axes inconnus.")
    st.badge(c.statut_validation.value, color="orange")
    if analyse.proposition_gemini is not None:
        avis = analyse.proposition_gemini
        with st.container(border=True, key="carte_gemini"):
            st.markdown("**Proposition Gemini**")
            st.text(f"{_libelle(avis.categorie)} · {_statut_technique(avis.statut.value)}")
            st.caption(avis.justification)
    if resultat.motif_blocage_externe:
        st.info(resultat.motif_blocage_externe)
    _afficher_assistance_gemini(resultat)
    st.subheader("Fiches retrouvées localement", anchor=False)
    if not analyse.recherche_rag.fiches:
        st.info("Aucune fiche pertinente n’a été retrouvée. Précisez le symptôme ou le code d’erreur si vous les connaissez.")
    for rang, retrouvee in enumerate(analyse.recherche_rag.fiches):
        fiche = retrouvee.fiche
        with st.expander(f"{fiche.titre} · {fiche.kb_id} · similarité {retrouvee.score:.3f}", expanded=rang == 0,
                         icon=":material/menu_book:"):
            if retrouvee.score_sur_passage_erreur:
                st.caption("Similarité calculée sur le passage contenant le code d’erreur commun.")
            st.markdown("**Solution documentée**")
            st.text(fiche.solution)
            if fiche.precautions:
                st.markdown("**Précautions**")
                st.warning(fiche.precautions)
            if fiche.source_url.startswith("https://"):
                st.link_button(f"Documentation · {fiche.source_organisation}", fiche.source_url)


def _declaration(base, audio, gemini, cle_gemini):
    parcours = st.empty()
    if st.session_state.get("ticket_cree") is not None:
        _etapes(parcours, 5)
        st.success(f"Ticket #{st.session_state['ticket_cree']} créé. Il est disponible dans l’espace technicien.")
        st.button("Déclarer un autre incident", on_click=_nouveau_brouillon, type="primary", icon=":material/add:")
        return
    numero = st.session_state.get("numero_brouillon", 0)
    cle_modalite = f"b{numero}_modalite"
    if cle_modalite not in st.session_state:
        st.session_state[cle_modalite] = st.session_state.get(f"{cle_modalite}_memorisee", "texte")
    with st.container(key="choix_modalite"):
        modalite = st.radio("Mode de déclaration", ("texte", "audio", "image"), format_func=_MODALITES.get,
                            horizontal=True, key=cle_modalite)
    st.session_state[f"{cle_modalite}_memorisee"] = modalite
    prefixe = f"b{numero}_{modalite}"
    extraction = None
    if modalite == "audio":
        with st.container(border=True, key="carte_audio"):
            st.markdown("**Enregistrement ou fichier audio**")
            extraction = _audio(prefixe, audio, audio.active and bool((getenv("GROQ_API_KEY") or "").strip()))
    elif modalite == "image":
        with st.container(border=True, key="carte_image"):
            st.markdown("**Capture d’écran**")
            extraction = _image(prefixe, gemini, gemini.vision_active and cle_gemini)

    with st.container(border=True, key="carte_declaration"):
        cle_saisie = f"{prefixe}_saisie"
        if cle_saisie not in st.session_state:
            st.session_state[cle_saisie] = st.session_state.get(f"{prefixe}_texte", "")
        texte = st.text_area("Description de l’incident (obligatoire)", key=cle_saisie, max_chars=4000, height=116,
                             placeholder="Ex. Le VPN Windows affiche l’erreur 809 lors de la connexion.")
        st.session_state[f"{prefixe}_texte"] = texte
        col_i, col_u = st.columns(2)
        for axe in ("impact", "urgence"):
            cle = f"{prefixe}_{axe}"
            if cle not in st.session_state:
                st.session_state[cle] = st.session_state.get(f"{cle}_memorise")
        impact = col_i.selectbox("Impact", (None, *MATRICE_PRIORITE), format_func=lambda v: v or "Inconnu",
                                 placeholder="Choisir l’impact", key=f"{prefixe}_impact")
        urgence = col_u.selectbox("Urgence", (None, *MATRICE_PRIORITE["faible"]), format_func=lambda v: v or "Inconnue",
                                  placeholder="Choisir l’urgence", key=f"{prefixe}_urgence")
        st.session_state[f"{prefixe}_impact_memorise"] = impact
        st.session_state[f"{prefixe}_urgence_memorise"] = urgence
        empreinte = sha256(texte.encode("utf-8", errors="surrogatepass")).hexdigest()
        signature_confirmation = f"{prefixe}_confirmation_{empreinte}_{id(extraction)}"
        correction_requise = modalite == "image" and extraction is not None and extraction.correction_manuelle_obligatoire
        correction_confirmee = False
        if correction_requise:
            texte_corrige = (description_suffisante(texte) and not caracteres_unicode_suspects(texte)
                            and not indices_encodage_suspect(texte) and not extraction.synthese_initiale_inchangee(texte))
            if texte.strip() and not texte_corrige:
                st.warning("Rédigez une description relue et corrigée, sans caractère ni encodage suspect.")
            correction_confirmee = st.checkbox(
                "J’ai relu la capture et saisi manuellement une description corrigée.",
                key=f"{signature_confirmation}_correction", disabled=not texte_corrige,
            ) and texte_corrige
        signataire, accord = st.session_state.get(f"{prefixe}_confirmation_memorisee", (None, False))
        if signature_confirmation not in st.session_state:
            st.session_state[signature_confirmation] = accord and signataire == signature_confirmation
        confirmation_disponible = not correction_requise or correction_confirmee
        if not confirmation_disponible:
            st.session_state[signature_confirmation] = False
        confirme = st.checkbox("Je confirme cette description", key=signature_confirmation,
                               disabled=not confirmation_disponible) and confirmation_disponible
        st.session_state[f"{prefixe}_confirmation_memorisee"] = (signature_confirmation, confirme)
        gemini_disponible = (not correction_requise and cle_gemini and bool(gemini.modele)
                            and (gemini.classification_active or gemini.assistance_active))
        cle_accord = f"{signature_confirmation}_gemini"
        lecteur, accord = st.session_state.get(f"{prefixe}_gemini_memorise", (None, False))
        if cle_accord not in st.session_state:
            st.session_state[cle_accord] = accord and lecteur == cle_accord and gemini_disponible
        autorise = st.checkbox("Autoriser Gemini à traiter la description filtrée pour cette analyse",
                                disabled=not gemini_disponible, key=cle_accord)
        st.session_state[f"{prefixe}_gemini_memorise"] = (cle_accord, autorise)
    signature = (prefixe, empreinte, impact, urgence, confirme, autorise, id(extraction), gemini, gemini_disponible)
    en_cours = st.session_state.get("analyse_active")
    if en_cours and en_cours[0] != signature:
        st.session_state.pop("analyse_active", None)
        en_cours = None
    _etapes(parcours, 4 if en_cours else 3 if confirme else 2 if texte.strip() else 1)
    ml_indisponible = en_cours is not None and en_cours[1].analyse.classification.categorie_ml is None
    libelle_analyse = "Relancer l’analyse locale" if ml_indisponible else "Analyser le ticket"
    if st.button(libelle_analyse, type="primary", key="lancer_analyse", icon=":material/analytics:",
                 disabled=not confirme or (en_cours is not None and not ml_indisponible)):
        try:
            with st.spinner("Analyse de la description confirmée…"):
                resultat = analyser_declaration(
                    texte, modalite=modalite, impact=impact, urgence=urgence, configuration=gemini,
                    confirmation_utilisateur=confirme, autorisation_gemini=autorise and not ml_indisponible, extraction=extraction,
                    correction_manuelle_confirmee=correction_confirmee,
                )
            en_cours = (signature, resultat, uuid4().hex)
            st.session_state["analyse_active"] = en_cours
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if en_cours:
        _, resultat, cle = en_cours
        if modalite == "image" and resultat.statut_extraction is not None:
            st.caption("Description confirmée par l’utilisateur. Extraction Vision "
                       + ("validée après relecture." if resultat.statut_extraction == "acceptee" else "écartée au profit de la saisie manuelle."))
        _resultat_analyse(resultat)
        if st.button("Créer le ticket", type="primary", key="creer_ticket", icon=":material/add_task:"):
            try:
                identifiant = base.creer_ticket_avec_analyse(
                    resultat.texte_confirme, resultat.analyse, modalite=modalite, cle_creation=cle,
                    confirmation_utilisateur=confirme, statut_extraction=resultat.statut_extraction,
                    reponses_gemini=resultat.reponses_gemini,
                )
                st.session_state["ticket_cree"] = identifiant
                st.session_state.pop("analyse_active", None)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def _afficher_analyse_historique(a, sources):
    st.caption(_date_affichee(a["horodatage"]))
    modele, metier = st.columns(2)
    with modele:
        st.markdown("**Prédiction ML enregistrée**")
        st.text(f"{_libelle(a['categorie_ml'])} · confiance {_pourcentage(a['confiance_ml'])}")
        st.text(f"Modèle {_libelle(a['version_modele_ml'])} · seuil {_pourcentage(a['seuil_ml'])}")
        st.text(f"Routage initial : {a['routage_initial']}\nDécision de routage : {a['decision_routage']}")
        st.text(f"Avis Gemini : {_libelle(a['categorie_gemini'])} · "
                f"{_statut_technique(a['statut_gemini']) if a['statut_gemini'] else 'Non sollicité'}")
        st.text(f"Assistance Gemini : {_statut_technique(a['statut_assistance'])}")
    with metier:
        st.markdown("**Règles métier**")
        st.text(f"Impact : {_libelle(a['impact'])}\nUrgence : {_libelle(a['urgence'])}")
        st.badge(a["priorite_metier"], color=_priorite_couleur(a["priorite_metier"]))
    if sources:
        st.markdown("**Sources documentaires enregistrées**")
        st.dataframe(pd.DataFrame([{
            "Rang": r["rang"], "Fiche": r["kb_id"], "Version": r["version"], "Similarité": r["score"],
            "Citée par l’assistance": "Oui" if r["utilisee"] else "Non",
        } for r in sources]), hide_index=True,
                     column_config={"Similarité": st.column_config.NumberColumn(format="%.3f")})
    else:
        st.caption("Aucune source documentaire enregistrée pour cette analyse.")


def _valeur_dossier(ticket, champ):
    proposition = "categorie_ml" if champ == "categorie" else "priorite_metier"
    for cle, origine in ((f"{champ}_validee", "Validée V2"), (f"{champ}_historique", "Historique V1"),
                         (proposition, "Prédite · à valider" if champ == "categorie" else "Métier · à valider")):
        if ticket[cle] is not None:
            return ticket[cle], origine
    return "Non renseigné", None


def _afficher_file(tickets):
    libelles = ("Ticket", "Création", "Statut", "Modalité", "Catégorie", "Priorité")
    entetes = "".join(f'<th scope="col">{s}</th>' for s in libelles)
    css_couleur = {"blue": "bleu", "green": "vert", "orange": "orange", "red": "rouge", "gray": "gris"}
    tableau = []
    for ticket in tickets:
        categorie, provenance_cat = _valeur_dossier(ticket, "categorie")
        priorite, provenance_prio = _valeur_dossier(ticket, "priorite")
        couleur_statut = css_couleur[_statut_couleur(ticket["statut"])]
        couleur_priorite = css_couleur[_priorite_couleur(priorite)]
        valeurs = [
            f"<strong>#{ticket['id']}</strong>", escape(_date_affichee(ticket["date"])),
            f'<span class="smartit-puce smartit-puce-{couleur_statut}">{escape(_libelle(ticket["statut"]))}</span>',
            _MODALITES.get(ticket["modalite"], "Inconnue"), escape(categorie),
            f'<span class="smartit-puce smartit-puce-{couleur_priorite}">{escape(priorite)}</span>',
        ]
        for index, origine in ((4, provenance_cat), (5, provenance_prio)):
            if origine:
                valeurs[index] += f'<span class="smartit-origine">{origine}</span>'
        colonnes = "".join(f'<td data-label="{label}">{valeur}</td>'
                           for label, valeur in zip(libelles, valeurs, strict=True))
        tableau.append(f"<tr>{colonnes}</tr>")
    st.html(f'<table class="smartit-file" aria-label="File des incidents"><thead><tr>{entetes}</tr></thead>'
            f'<tbody>{"".join(tableau)}</tbody></table>')


def _chronologie(historique):
    st.markdown("**Événements du dossier**")
    if not historique["evenements"]:
        st.caption("Aucun événement enregistré.")
    decisions = {d["id"]: d for d in historique["validations"]}
    avec_evenement = set()
    with st.container(key="chronologie"):
        for evenement in reversed(historique["evenements"]):
            identifiant = evenement["id"]
            titre = _EVENEMENTS[evenement["evenement"]]
            with st.expander(f"{titre} · {_date_affichee(evenement['horodatage'])}", icon=":material/history:"):
                st.caption(f"Événement #{identifiant} · Ticket #{evenement['ticket_id']}")
                st.caption(f"Horodatage enregistré · {evenement['horodatage']}")
                if evenement["acteur"]:
                    st.text(f"Acteur : {evenement['acteur']}")
                if evenement["statut_avant"] or evenement["statut_apres"]:
                    st.text(f"Statut avant : {_libelle(evenement['statut_avant'])}\n"
                            f"Statut après : {_libelle(evenement['statut_apres'])}")
                if evenement["analyse_id"] is not None:
                    st.caption(f"Analyse associée #{evenement['analyse_id']}")
                if evenement["motif"]:
                    st.markdown("**Motif**")
                    st.text(evenement["motif"])
                if (decision := decisions.get(evenement["validation_id"])) is not None:
                    _detail_decision(decision)
                    avec_evenement.add(decision["id"])
    for decision in historique["validations"]:
        if decision["id"] not in avec_evenement:
            with st.expander(f"Décision humaine #{decision['id']}"):
                _detail_decision(decision)


def _detail_decision(decision):
    st.caption(f"Décision #{decision['id']} · {_date_affichee(decision['horodatage'])}")
    st.caption(f"Horodatage enregistré · {decision['horodatage']}")
    st.text(f"Technicien : {decision['technicien']}\n"
            f"Catégorie validée : {decision['categorie'] or 'Sans modification'}\n"
            f"Priorité finale : {decision['priorite'] or 'Sans modification'}")
    if decision["analyse_id"] is not None:
        st.caption(f"Analyse examinée #{decision['analyse_id']}")
    st.markdown("**Justification du technicien**")
    st.text(decision["justification"])
    if decision["reponse_finale"]:
        st.markdown("**Réponse finale**")
        st.text(decision["reponse_finale"])


def _technicien(base):
    st.warning("Espace démonstratif. L’alias identifie une décision saisie et ne constitue pas une authentification.")
    tickets = base.lister_tickets()
    if not tickets:
        st.info("La file ne contient aucun ticket.")
        return
    st.subheader("File des incidents", anchor=False)
    with st.container(key="carte_filtres_tickets", border=True):
        recherche, filtres, canal = st.columns((2, 1, 1))
        motif = recherche.text_input("Rechercher un numéro, une description ou une catégorie", key="recherche_ticket").strip().casefold()
        statuts = filtres.multiselect("Statuts", STATUTS, key="filtre_statut", placeholder="Tous les statuts")
        modalite = canal.selectbox("Modalité", ("toutes", "texte", "audio", "image", None),
                                  format_func=lambda v: _MODALITES.get(v, "Toutes"), key="filtre_modalite")
    tickets = [t for t in tickets if (not statuts or t["statut"] in statuts) and (modalite == "toutes" or t["modalite"] == modalite)
               and motif in " ".join(str(t.get(k) or "") for k in ("id", "texte", "categorie", "categorie_ml")).casefold()]
    if not tickets:
        st.info("Aucun ticket ne correspond aux filtres.")
        return
    st.caption(f"{len(tickets)} ticket(s) · Dates V2 affichées en heure de Casablanca (Africa/Casablanca).")
    page = st.pagination((len(tickets) + 9) // 10, key="page_file") if len(tickets) > 10 else 1
    visibles = tickets[(page - 1) * 10:page * 10]
    with st.container(border=True, key="carte_file"):
        _afficher_file(visibles)
        choix = {t["id"]: t for t in visibles}
        ticket_id = st.selectbox("Ouvrir le dossier", list(choix), format_func=lambda n: f"Ticket #{n}", key="ticket_selectionne")
    ticket = choix[ticket_id]
    historique = base.historique_ticket(ticket_id)
    st.subheader(f"Dossier #{ticket_id}", anchor=False)
    with st.container(border=True, key="carte_dossier"):
        st.badge(_libelle(ticket["statut"]), color=_statut_couleur(ticket["statut"]))
        st.caption(f"{_MODALITES.get(ticket['modalite'], 'Inconnue')} · {_date_affichee(ticket['date'])}")
        if ticket["description_confirmee"] is None:
            st.caption("Description historique dont la confirmation n’est pas tracée.")
        st.text(ticket["description_confirmee"] or ticket["texte"] or "Description indisponible.")
    onglet_analyse, onglet_historique, onglet_action = st.tabs(("Analyses et sources", "Historique", "Décision"))
    with onglet_analyse:
        if not historique["analyses"]:
            st.info("Aucune prédiction originale ne peut être attribuée à ce ticket historique.")
        for index, analyse in enumerate(historique["analyses"]):
            titre = f"Analyse #{analyse['id']}" + (" · initiale" if index == 0 else "")
            with st.expander(titre, expanded=index in (0, len(historique["analyses"]) - 1)):
                _afficher_analyse_historique(analyse, [s for s in historique["sources_rag"] if s["analyse_id"] == analyse["id"]])
    with onglet_historique:
        _chronologie(historique)
    with onglet_action:
        _decision(base, ticket)


def _decision(base, ticket):
    identifiant = ticket["id"]
    st.markdown("**Décision humaine au dossier**")
    st.text(f"Catégorie validée V2 : {_libelle(ticket['categorie_validee'])}\n"
            f"Priorité finale V2 : {_libelle(ticket['priorite_validee'])}")
    if ticket["categorie_historique"] or ticket["priorite_historique"]:
        st.caption(f"Valeurs héritées de V1 · {_libelle(ticket['categorie_historique'])} / "
                   f"{_libelle(ticket['priorite_historique'])}")
    with st.form(f"decision_{identifiant}"):
        tech = st.text_input("Alias du technicien", key=f"alias_{identifiant}")
        c1, c2 = st.columns(2)
        categorie = c1.selectbox("Catégorie validée", (None, *CATEGORIES), format_func=lambda v: v or "Sans modification",
                                 key=f"categorie_{identifiant}")
        priorite = c2.selectbox("Priorité validée", (None, *PRIORITES), format_func=lambda v: v or "Sans modification",
                                key=f"priorite_{identifiant}")
        justification = st.text_area("Justification (obligatoire)", key=f"justification_{identifiant}", max_chars=1500)
        reponse = st.text_area("Réponse finale (facultative)", key=f"reponse_{identifiant}", max_chars=4000)
        resoudre = st.checkbox("Marquer comme résolu", key=f"resoudre_{identifiant}")
        valider = st.form_submit_button("Enregistrer la décision", type="primary", icon=":material/fact_check:")
    if valider:
        try:
            base.enregistrer_validation(identifiant, technicien=tech.strip(), justification=justification,
                                        categorie=categorie, priorite=priorite, reponse_finale=reponse.strip() or None,
                                        analyse_id=ticket["derniere_analyse_id"], resoudre=resoudre)
            st.session_state["message_technicien"] = f"Décision enregistrée pour le ticket #{identifiant}."
            st.rerun()
        except (ValueError, LookupError) as exc:
            st.error(str(exc))
    with st.form(f"statut_{identifiant}"):
        c1, c2 = st.columns(2)
        statut = c1.selectbox("Changer le statut", STATUTS[:2], index=None, placeholder="Choisir un statut")
        acteur = c2.text_input("Alias pour le changement de statut")
        motif = st.text_input("Motif du changement")
        appliquer = st.form_submit_button("Appliquer le statut")
    if appliquer:
        try:
            if base.changer_statut(identifiant, statut, technicien=acteur.strip(), motif=motif):
                st.session_state["message_technicien"] = f"Statut du ticket #{identifiant} mis à jour."
                st.rerun()
            st.info("Le ticket a déjà ce statut.")
        except (ValueError, LookupError) as exc:
            st.error(str(exc))


def main():
    st.set_page_config(page_title="SmartIT Helpdesk AI V2", page_icon=":material/support_agent:", layout="wide",
                       initial_sidebar_state="auto")
    st.html(RACINE_PROJET / "assets" / "smartit_v2.css")
    avertissements = []
    try:
        gemini = ConfigurationGemini.depuis_environnement()
    except ValueError:
        gemini = ConfigurationGemini()
        avertissements.append("Configuration Gemini invalide. Analyse locale disponible.")
    try:
        audio = ConfigurationAudio.depuis_environnement()
    except ValueError:
        audio = ConfigurationAudio()
        avertissements.append("Configuration Groq invalide. Saisie manuelle disponible.")
    cle_gemini = cle_gemini_disponible()
    with st.sidebar:
        st.html('<div class="smartit-marque"><span class="smartit-monogramme" aria-hidden="true">S</span>'
                '<div><div class="smartit-nom">SmartIT Helpdesk AI</div>'
                '<div class="smartit-edition">V2.0</div></div></div>')
        espace = st.radio("Navigation", _ESPACES, key="navigation", label_visibility="collapsed",
                          format_func=lambda v: f":material/{_ICONE_ESPACE[v]}: {v}")
        st.divider()
        st.markdown("**Services d’analyse**")
        st.caption(f"Modèle ML expérimental configuré · {VERSION_EXPERIMENTALE}")
        gemini_configure = cle_gemini and bool(gemini.modele)
        for nom, actif, configure in (
            ("Gemini classification", gemini.classification_active, gemini_configure),
            ("Gemini assistance RAG", gemini.assistance_active, gemini_configure),
            ("Gemini Vision", gemini.vision_active, cle_gemini),
            ("Groq audio", audio.active, bool((getenv("GROQ_API_KEY") or "").strip())),
        ):
            etat = "configuré" if actif and configure else "clé ou modèle manquant" if actif else "désactivé"
            st.badge(f"{nom} · {etat}", color="blue" if actif and configure else "gray")
    with st.container(key="entete_page"):
        st.header(espace, anchor=False)
        st.markdown(_DESCRIPTION_ESPACE[espace])
    for message in avertissements:
        st.warning(message)
    chemin = Path(getenv("SMARTIT_V2_DB_PATH", str(RACINE_PROJET / "tickets_v2.db"))).resolve()
    if not chemin.is_file():
        st.error("Base tickets_v2.db indisponible. Préparez une copie V2 avec le script de migration.")
        return
    originale = RACINE_PROJET / "tickets.db"
    if originale.is_file() and chemin.samefile(originale):
        st.error("Utilisez une copie SQLite V2 distincte de tickets.db.")
        return
    base = BaseTicketsV2(chemin)
    try:
        if espace == _ESPACES[0]:
            _declaration(base, audio, gemini, cle_gemini)
        elif espace == _ESPACES[1]:
            message = st.session_state.pop("message_technicien", None)
            if message:
                st.success(message)
            _technicien(base)
        else:
            afficher_dashboard(base)
    except (sqlite3.Error, OSError, ValueError):
        st.error("Impossible d’accéder à la base V2 ou au résultat local. Vérifiez la configuration et réessayez.")


if __name__ == "__main__":
    main()
