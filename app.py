import json
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv

# Charger les clés API AVANT d'importer les modules
load_dotenv()

from modules.classification import classer_ticket
from modules.similarite import trouver_similaires
from modules.ia_generative import (
    classer_avec_gemini,
    generer_assistance,
    CATEGORIES_OFFICIELLES,
    PRIORITES_OFFICIELLES,
)
from modules.base import ajouter_ticket, charger_tous_tickets, resoudre_ticket

st.set_page_config(
    page_title="SmartIT Helpdesk AI",
    page_icon="🛠️",
    layout="wide",
)

st.title("🛠️ SmartIT Helpdesk AI")
st.caption("Système intelligent de classification et d'assistance au traitement des incidents informatiques")

# Barre latérale de navigation (3 pages officielles du guide)
page = st.sidebar.radio(
    "Navigation",
    ["1. Déclarer un incident", "2. Espace technicien", "3. Tableau de bord"],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Architecture hybride :**\n"
    "- **ML local (TF-IDF + Reg. Logistique)** : tri rapide et hors ligne.\n"
    "- **Gemini AI** : renfort si confiance < 60 % et aide à la résolution."
)

# ==============================================================================
# PAGE 1 : DÉCLARER UN INCIDENT
# ==============================================================================
if page == "1. Déclarer un incident":
    st.header("📝 Déclarer un nouvel incident informatique")

    # Règle éthique et sécurité du guide (page 16)
    st.warning(
        "🔒 **Sécurité & Confidentialité :** Ne saisissez jamais votre mot de passe ni aucune donnée personnelle sensible dans ce formulaire."
    )

    texte_ticket = st.text_area(
        "Décrivez votre problème informatique en détail :",
        height=130,
        placeholder="Exemple : Depuis ce matin, impossible de me connecter au VPN depuis mon domicile, j'ai une erreur 809...",
    )

    if st.button("🚀 Analyser et envoyer le ticket", type="primary"):
        if not texte_ticket.strip():
            st.error("Veuillez décrire votre problème avant d'envoyer le ticket.")
        else:
            with st.spinner("Analyse par le modèle Machine Learning et l'IA générative en cours..."):
                # 1. Classification par notre modèle Machine Learning
                res_ml = classer_ticket(texte_ticket)
                categorie_finale = res_ml["categorie"]
                priorite_finale = res_ml["priorite"]
                confiance_cat = res_ml["confiance_categorie"]

                # 2. Système hybride (Module 4) : si confiance ML < 60%, demander l'avis de Gemini
                avis_gemini = None
                if res_ml["a_verifier"]:
                    try:
                        avis_gemini = classer_avec_gemini(texte_ticket)
                        categorie_finale = avis_gemini.get("categorie", categorie_finale)
                        priorite_finale = avis_gemini.get("priorite", priorite_finale)
                    except Exception as e:
                        st.warning(f"Renfort Gemini indisponible momentanément ({e}). Conservation du choix ML.")

                # 3. Recherche des 3 tickets similaires dans la base de solutions (Module 5)
                df_similaires = trouver_similaires(texte_ticket, k=3)

                # 4. Assistance générative au technicien (Module 6)
                try:
                    assistance = generer_assistance(
                        texte_ticket, categorie_finale, priorite_finale, df_similaires
                    )
                except Exception as e:
                    assistance = {
                        "resume": "Analyse automatique indisponible.",
                        "cause_probable": f"Erreur API Gemini : {e}",
                        "etapes": ["Vérifier manuellement le ticket."],
                        "reponse_utilisateur": "Bonjour, votre ticket a bien été enregistré et sera traité par un technicien.",
                        "escalade": True,
                    }

                # 5. Sauvegarde dans la base SQLite (Module 7)
                ticket_id = ajouter_ticket(
                    texte_ticket, categorie_finale, priorite_finale, confiance_cat, assistance
                )

            st.success(f"✅ Ticket **#{ticket_id}** enregistré avec succès dans la base de données !")

            # Affichage des résultats de classification
            col1, col2, col3 = st.columns(3)
            col1.metric("Catégorie retenue", categorie_finale)
            col2.metric("Priorité retenue", priorite_finale)
            col3.metric("Confiance modèle ML", f"{confiance_cat:.0%}")

            if res_ml["a_verifier"]:
                st.info(
                    f"🤖 **Mode Hybride activé :** La confiance du modèle ML ({confiance_cat:.0%}) était inférieure à 60 %. "
                    f"Prédiction ML initiale : *{res_ml['categorie']}* ({res_ml['priorite']}). "
                    + (f"Gemini a confirmé/ajusté vers **{categorie_finale}** ({priorite_finale}) : *{avis_gemini.get('justification', '')}*" if avis_gemini else "")
                )

            # Affichage de l'analyse générative et des solutions similaires
            col_gauche, col_droite = st.columns([1.2, 1])

            with col_gauche:
                st.subheader("🧠 Assistance IA (préparée pour le technicien)")
                if assistance.get("escalade"):
                    st.error("⚠️ **Escalade recommandée :** Aucune solution exacte trouvée dans la base, transmission à un spécialiste.")
                st.markdown(f"**Résumé :** {assistance.get('resume', '')}")
                st.markdown(f"**Cause probable :** {assistance.get('cause_probable', '')}")
                st.markdown("**Étapes de résolution proposées :**")
                for idx, etape in enumerate(assistance.get("etapes", []), 1):
                    st.markdown(f"{idx}. {etape}")

                st.text_area(
                    "Brouillon de réponse utilisateur (en attente de validation technicien) :",
                    value=assistance.get("reponse_utilisateur", ""),
                    height=110,
                    disabled=True,
                )

            with col_droite:
                st.subheader("📚 Fiches similaires déjà résolues")
                for _, row in df_similaires.iterrows():
                    with st.expander(f"Score {row['score']:.0%} — {row['probleme'][:65]}..."):
                        st.markdown(f"**Problème :** {row['probleme']}")
                        st.markdown(f"**Solution vérifiée :** {row['solution']}")

# ==============================================================================
# PAGE 2 : ESPACE TECHNICIEN
# ==============================================================================
elif page == "2. Espace technicien":
    st.header("👨‍💻 Espace Technicien — File de traitement et validation")
    st.caption("Les tickets sont automatiquement triés par priorité (Haute > Moyenne > Basse). Le technicien valide toujours avant envoi.")

    df_tickets = charger_tous_tickets()

    if df_tickets.empty:
        st.info("Aucun ticket enregistré pour le moment.")
    else:
        filtre_statut = st.selectbox("Filtrer par statut :", ["Tous", "Nouveau", "Résolu"])
        if filtre_statut != "Tous":
            df_tickets = df_tickets[df_tickets["statut"] == filtre_statut]

        st.dataframe(
            df_tickets[["id", "date", "priorite", "categorie", "confiance", "statut", "texte"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.subheader("🔍 Traiter et valider un ticket")

        ticket_ids = df_tickets["id"].tolist()
        if ticket_ids:
            id_selectionne = st.selectbox("Sélectionner le numéro du ticket (#ID) :", ticket_ids)
            ticket = df_tickets[df_tickets["id"] == id_selectionne].iloc[0]

            st.markdown(f"**Date :** {ticket['date']} | **Statut actuel :** `{ticket['statut']}` | **Confiance ML :** `{ticket['confiance']:.0%}`")
            st.info(f"**Description du ticket :**\n\n{ticket['texte']}")

            # Charger l'assistance JSON sauvegardée
            try:
                assist = json.loads(ticket["assistance_json"]) if ticket["assistance_json"] else {}
            except Exception:
                assist = {}

            if assist:
                with st.expander("Voir le diagnostic IA (Résumé, Cause, Étapes)", expanded=True):
                    st.markdown(f"**Résumé :** {assist.get('resume', 'N/A')}")
                    st.markdown(f"**Cause probable :** {assist.get('cause_probable', 'N/A')}")
                    for i, et in enumerate(assist.get("etapes", []), 1):
                        st.markdown(f"{i}. {et}")

            # Formulaire de validation humaine (éthique : le technicien a le dernier mot)
            with st.form(key=f"form_valider_{id_selectionne}"):
                c1, c2 = st.columns(2)
                idx_cat = CATEGORIES_OFFICIELLES.index(ticket["categorie"]) if ticket["categorie"] in CATEGORIES_OFFICIELLES else 0
                idx_prio = PRIORITES_OFFICIELLES.index(ticket["priorite"]) if ticket["priorite"] in PRIORITES_OFFICIELLES else 1

                cat_validee = c1.selectbox("Confirmer ou corriger la catégorie :", CATEGORIES_OFFICIELLES, index=idx_cat)
                prio_validee = c2.selectbox("Confirmer ou corriger la priorité :", PRIORITES_OFFICIELLES, index=idx_prio)

                rep_validee = st.text_area(
                    "Réponse finale à envoyer à l'utilisateur (modifiable par le technicien) :",
                    value=ticket["reponse_finale"] or "",
                    height=130,
                )

                if st.form_submit_button("✅ Valider la solution et marquer comme Résolu", type="primary"):
                    resoudre_ticket(int(id_selectionne), cat_validee, prio_validee, rep_validee)
                    st.success(f"Le ticket #{id_selectionne} a été validé et marqué comme Résolu !")
                    st.rerun()

# ==============================================================================
# PAGE 3 : TABLEAU DE BORD
# ==============================================================================
elif page == "3. Tableau de bord":
    st.header("📊 Tableau de bord du service informatique")

    df_tickets = charger_tous_tickets()

    if df_tickets.empty:
        st.info("Aucune donnée disponible pour le tableau de bord.")
    else:
        # Indicateurs clés (KPI)
        total = len(df_tickets)
        nouveaux = len(df_tickets[df_tickets["statut"] == "Nouveau"])
        resolus = len(df_tickets[df_tickets["statut"] == "Résolu"])
        conf_moy = df_tickets["confiance"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total tickets", total)
        k2.metric("À traiter (Nouveau)", nouveaux)
        k3.metric("Tickets résolus", resolus)
        k4.metric("Confiance ML moyenne", f"{conf_moy:.0%}")

        st.markdown("---")
        g1, g2, g3 = st.columns(3)

        with g1:
            fig_cat = px.bar(
                df_tickets["categorie"].value_counts().reset_index(),
                x="categorie",
                y="count",
                title="Tickets par catégorie",
                labels={"categorie": "Catégorie", "count": "Nombre"},
                color="categorie",
            )
            fig_cat.update_layout(showlegend=False)
            st.plotly_chart(fig_cat, use_container_width=True)

        with g2:
            fig_prio = px.pie(
                df_tickets,
                names="priorite",
                title="Répartition par priorité",
                color="priorite",
                color_discrete_map={"Haute": "#EF553B", "Moyenne": "#FFA15A", "Basse": "#00CC96"},
            )
            st.plotly_chart(fig_prio, use_container_width=True)

        with g3:
            fig_statut = px.bar(
                df_tickets["statut"].value_counts().reset_index(),
                x="statut",
                y="count",
                title="Tickets par statut",
                labels={"statut": "Statut", "count": "Nombre"},
                color="statut",
            )
            fig_statut.update_layout(showlegend=False)
            st.plotly_chart(fig_statut, use_container_width=True)