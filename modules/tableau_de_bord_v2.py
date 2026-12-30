"""Tableau de bord Streamlit à partir des agrégats SQLite V2."""

from datetime import date
from math import ceil

from collections import Counter

import plotly.graph_objects as go
import altair as alt
import pandas as pd
import streamlit as st


_ORIGINES = {
    "validee": "Décision humaine V2",
    "historique": "Valeur héritée de V1",
    "proposee": "Proposition à valider",
    "manquante": "Valeur manquante",
}
_COULEURS_ORIGINE = dict(zip(_ORIGINES.values(), ("#17623c", "#475e76", "#205ebe", "#a05d13")))
_COULEURS_ORIGINE.update({"Prédiction ML": "#205ebe", "Calcul métier": "#205ebe"})
_MODALITES = {"texte": "Texte", "audio": "Audio", "image": "Image", None: "Inconnue"}


def _pourcentage(valeur):
    return f"{valeur:.1%}" if valeur is not None else "—"


def _ratio(numerateur, denominateur):
    return _pourcentage(numerateur / denominateur if denominateur else None)


def _barres(titre, lignes, legende, detail):
    cle = "carte_categories" if legende == "Catégorie" else "carte_priorites"
    with st.container(border=True, key=cle):
        st.subheader(titre, anchor=False)
        st.caption(detail)
        if not lignes:
            st.info("Aucune donnée disponible pour cette vue.")
            return
        donnees = pd.DataFrame(lignes, columns=(legende, "Origine", "Tickets"))
        donnees[legende] = donnees[legende].fillna("Non renseigné")
        chart = alt.Chart(donnees).mark_bar().encode(
            y=alt.Y(f"{legende}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=190),
                    scale=alt.Scale(paddingInner=.38, paddingOuter=.18)),
            x=alt.X("Tickets:Q", axis=alt.Axis(format="d", tickMinStep=1), title="Tickets"),
            color=alt.Color("Origine:N", scale=alt.Scale(domain=list(_COULEURS_ORIGINE),
                            range=list(_COULEURS_ORIGINE.values())), legend=None),
            tooltip=[alt.Tooltip(f"{legende}:N"), alt.Tooltip("Origine:N"), alt.Tooltip("Tickets:Q")],
        ).properties(height=max(101, len(donnees[legende].unique()) * 31))
        st.altair_chart(chart, width="stretch", theme=None)
        with st.expander(f"Données du graphique · {titre}"):
            st.table(donnees.set_index(legende))


def _repartitions(s):
    vues = ("Au dossier", "Prédictions et règles métier", "Décisions humaines")
    vue = st.segmented_control("Type de données", vues, default=vues[0], key="vue_statistiques")
    vue = vue or vues[0]
    if vue == vues[0]:
        titres = ("Catégorie au dossier", "Priorité au dossier")
        repartitions = [
            [(valeur, _ORIGINES[origine], n) for valeur, origine, n in s[cle]]
            for cle in ("repartition_categorie_dossier", "repartition_priorite_dossier")
        ]
        textes = ("La catégorie ML apparaît lorsque le dossier n’a aucune catégorie validée ou héritée.",
                  "La priorité métier apparaît lorsque le dossier n’a aucune priorité finale ou héritée.")
        st.html("""
            <p class="smartit-legende">
            <span class="smartit-puce smartit-puce-vert">Décision humaine V2</span>
            <span class="smartit-puce">Valeur héritée de V1</span>
            <span class="smartit-puce smartit-puce-bleu">Proposition à valider</span>
            <span class="smartit-puce smartit-puce-orange">Valeur manquante</span>
            </p>
        """)
    elif vue == vues[1]:
        titres = ("Catégories prédites", "Priorités métier")
        repartitions = [
            [(valeur, origine if valeur is not None else _ORIGINES["manquante"], n)
             for valeur, n in s[cle].items()]
            for cle, origine in (("par_categorie_predite", "Prédiction ML"), ("par_priorite_metier", "Calcul métier"))
        ]
        textes = ("Prédiction ML de la dernière analyse de chaque ticket.",
                  "Priorité calculée à partir de l’impact et de l’urgence de la dernière analyse.")
    else:
        titres = ("Catégories validées", "Priorités finales")
        repartitions = [
            [(valeur, _ORIGINES["validee"], n) for valeur, n in s[cle].items()]
            for cle in ("par_categorie_validee_v2", "par_priorite_validee_v2")
        ]
        textes = tuple(f"{sum(n for _, _, n in lignes)} ticket(s) sur {s['total']} ont une décision humaine V2 renseignée."
                       for lignes in repartitions)
    with st.container(key="graphiques_dossier"):
        for colonne, titre, lignes, etiquette, texte in zip(st.columns(2), titres, repartitions,
                                                         ("Catégorie", "Priorité"), textes, strict=True):
            with colonne:
                _barres(titre, lignes, etiquette, texte)


def _evolution(par_jour):
    with st.container(border=True, key="carte_evolution"):
        st.subheader("Évolution des incidents", anchor=False)
        st.caption("Jours avec création · dates UTC pour la V2, dates conservées pour la V1.")
        jours = pd.DataFrame([{"Date": k, "Tickets": v} for k, v in par_jour.items() if k is not None])
        if jours.empty:
            st.info("Aucune date exploitable pour le graphique.")
        else:
            reperes = jours["Date"].iloc[::ceil(len(jours) / 6)].tolist()
            if reperes[-1] != jours["Date"].iloc[-1]:
                reperes.append(jours["Date"].iloc[-1])
            dates = (date.fromisoformat(valeur) for valeur in reperes)
            graduations = [alt.DateTime(year=d.year, month=d.month, date=d.day, utc=True) for d in dates]
            base = alt.Chart(jours).encode(
                x=alt.X("Date:T", title=None, scale=alt.Scale(type="utc"),
                        axis=alt.Axis(format="%d/%m/%Y", values=graduations, labelOverlap="greedy")),
                y=alt.Y("Tickets:Q", axis=alt.Axis(tickMinStep=1, format="d")),
                tooltip=[alt.Tooltip("Date:N"), alt.Tooltip("Tickets:Q")],
            )
            chart = (base.mark_line(point=True, color="#205ebe") if len(jours) > 1
                     else base.mark_point(filled=True, size=88, color="#205ebe"))
            st.altair_chart(chart.properties(height=205), width="stretch", theme=None)
            with st.expander("Données du graphique · Évolution"):
                st.table(jours.set_index("Date"))
        if par_jour.get(None):
            st.caption(f"{par_jour[None]} ticket(s) sans date exploitable.")


def _modalites(par_modalite):
    with st.container(border=True, key="carte_modalites"):
        st.subheader("Modalités des tickets", anchor=False)
        donnees = pd.DataFrame([{"Modalité": _MODALITES[k], "Tickets": v} for k, v in par_modalite.items()])
        chart = alt.Chart(donnees).mark_arc(innerRadius=53, outerRadius=79, stroke="#fff", strokeWidth=2).encode(
            theta=alt.Theta("Tickets:Q", stack=True),
            color=alt.Color("Modalité:N", scale=alt.Scale(domain=list(_MODALITES.values()),
                            range=["#205ebe", "#17623c", "#925209", "#677e96"]), legend=None),
            tooltip=["Modalité:N", "Tickets:Q"],
        ).properties(height=168)
        st.altair_chart(chart, width="stretch", theme=None)
        st.caption(" · ".join(f"{r.Modalité} {r.Tickets}" for r in donnees.itertuples(index=False)))
        with st.expander("Données du graphique · Modalités"):
            st.table(donnees.set_index("Modalité"))


def _totaux(lignes):
    resultat = Counter()
    for valeur, _, nombre in lignes:
        resultat[valeur or "À vérifier"] += nombre
    return resultat


def _graphiques(s):
    categories = _totaux(s["repartition_categorie_dossier"])
    priorites = _totaux(s["repartition_priorite_dossier"])
    statuts = {k or "Inconnu": v for k, v in s["par_statut"].items()}
    palette = ("#205EBE", "#008C95", "#7959C4", "#4096DC", "#CA6687", "#2B9473", "#8392A5")
    couleurs = {"Nouveau": "#205EBE", "En cours": "#EB851C", "Résolu": "#13865E",
                "Haute": "#D7474C", "Moyenne": "#EB851C", "Basse": "#13865E"}

    def barres(donnees, teintes):
        fig = go.Figure(go.Bar(x=list(donnees), y=list(donnees.values()), marker_color=teintes,
                               text=list(donnees.values()), textposition="outside", cliponaxis=False,
                               hovertemplate="%{x} · %{y}<extra></extra>"))
        sommet = max(donnees.values(), default=1)
        fig.update_yaxes(range=[0, sommet * 1.22], dtick=max(1, ceil(sommet / 5)), tickformat="d",
                         gridcolor="#E2EAF4", zeroline=False)
        fig.update_xaxes(automargin=True, tickangle=-32 if len(donnees) > 3 else 0)
        return fig

    pie = go.Figure(go.Pie(labels=list(priorites), values=list(priorites.values()), sort=False,
                           marker_colors=[couleurs.get(k, "#788699") for k in priorites],
                           textinfo="percent", textposition="inside", textfont_color="white"))
    pie.update_layout(legend=dict(orientation="h", x=.5, xanchor="center", y=-.04))
    return (barres(categories, list(palette)), pie,
            barres(statuts, [couleurs.get(k, "#788699") for k in statuts]))


def afficher_dashboard(base):
    s = base.indicateurs()
    total = s["total"]
    with st.container(key="kpi_operations"):
        a, b, c, d = st.columns(4)
        a.metric("Total", total, border=True)
        b.metric("À traiter (Nouveau)", s["nouveaux"], border=True)
        c.metric("Résolus", s["resolus"], border=True)
        d.metric("Confiance ML moyenne", _pourcentage(s["confiance_ml_moyenne"]), border=True)
    if not total:
        st.info("Aucun incident enregistré dans cette base.")
        return
    titres = ("Tickets par catégorie", "Répartition par priorité", "Tickets par statut")
    with st.container(key="graphiques_principaux"):
        for col, titre, fig in zip(st.columns(3), titres, _graphiques(s)):
            with col, st.container(border=True):
                st.markdown(f"**{titre}**")
                fig.update_layout(height=340, margin=dict(l=12, r=12, t=16, b=15),
                                  font=dict(color="#17365B", size=12), bargap=.35)
                st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    with st.expander("Statistiques avancées et supervision de l'IA"):
        st.metric("Taux de résolution", _ratio(s["resolus"], total))
        st.caption(f"{s['historiques']} dossier(s) issu(s) de la V1.")
        _avancees(s)


def _avancees(s):
    total = s["total"]
    _repartitions(s)
    with st.container(key="tendance_modalite"):
        tendance, modalites = st.columns((2, 1))
        with tendance:
            _evolution(s["par_jour"])
        with modalites:
            _modalites(s["par_modalite"])

    st.subheader("Supervision de l’intelligence artificielle", anchor=False)
    indicateurs = (
        ("Recours Gemini texte", _ratio(s["analyses_recours_gemini"], s["analyses_recours_mesure"]),
         f"{s['analyses_recours_gemini']}/{s['analyses_recours_mesure']} analyses mesurées avec réponse"),
        ("Confiance ML moyenne", _pourcentage(s["confiance_ml_moyenne"]),
         f"{s['nombre_confiances_ml']}/{total} tickets avec un score courant"),
        ("Correction humaine", _ratio(s["tickets_corriges"], s["tickets_correction_comparable"]),
         f"{s['tickets_corriges']}/{s['tickets_correction_comparable']} tickets comparables corrigés"),
        ("Désaccords ML/Gemini", _ratio(s["desaccords"], s["avis_comparables"]),
         f"{s['desaccords']}/{s['avis_comparables']} avis comparables en désaccord"),
    )
    with st.container(key="kpi_ia"):
        for col, (titre, valeur, volume) in zip(st.columns(4), indicateurs, strict=True):
            with col:
                st.metric(titre, valeur, border=True)
                st.caption(volume)
    st.caption("Le symbole — indique une mesure indisponible. Un taux de 0 % indique une mesure disponible sans événement.")
