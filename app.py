"""Tableau de bord MineOptima. Lancer avec streamlit run app.py."""
import altair as alt
import joblib
import pandas as pd
import streamlit as st

from simulator import PROFILES, SENSORS, SITES, readings, simulate
from src.train import MODEL_PATH

st.set_page_config(page_title="MineOptima · Simulation", page_icon="⛏", layout="wide")


@st.cache_resource(hash_funcs={type(MODEL_PATH): lambda path: (str(path), path.stat().st_mtime_ns)})
def load_model(path):
    return joblib.load(path)


def compare_chart(indicator, baseline, optimized, sites):
    rows = []
    for strategy, dispatch_plan in [("Classique", baseline), ("MineOptima", optimized)]:
        grouped = dispatch_plan.groupby("Destination")
        totals = grouped.size() if indicator == "Camions" else grouped[indicator].sum()
        for destination in sites:
            rows.append({"Site": destination, "Stratégie": strategy, indicator: totals.get(destination, 0)})
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Site:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Stratégie:N", y=alt.Y(field=indicator, type="quantitative", title=None),
        color=alt.Color("Stratégie:N", scale=alt.Scale(range=["#94a3b8", "#008878"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Site", "Stratégie", alt.Tooltip(field=indicator, type="quantitative", format=".2f")],
    ).properties(height=210)
    st.altair_chart(chart, width="stretch")


if not MODEL_PATH.exists():
    st.error("Modèles absents. Exécutez python -m src.train puis rechargez la page.")
    st.stop()
artifact = load_model(MODEL_PATH)

with st.sidebar:
    st.title("⛏ MineOptima")
    st.caption("SIMULATEUR DE FLOTTE")
    count = st.slider("Camions à répartir", 1, 100, 18)
    if "sites" not in st.session_state:
        st.session_state.sites = list(SITES)
    if "sensor_frame" not in st.session_state:
        st.session_state.sensor_frame = readings(sites=st.session_state.sites)
        st.session_state.profiles = dict.fromkeys(st.session_state.sites, "Normal")
        st.session_state.profiles["C1"] = "Critique"

    sites = st.session_state.sites
    frame = st.session_state.sensor_frame
    profiles = st.session_state.profiles
    if st.button("➕ Ajouter un concasseur", use_container_width=True):
        new_site = f"C{len(sites) + 1}"
        sites.append(new_site)
        frame.loc[new_site] = PROFILES["Normal"]
        profiles[new_site] = "Normal"
        st.session_state.selected_site = new_site
        st.rerun()
    site = st.selectbox("Concasseur à modifier", sites, key="selected_site")
    profile = st.radio("État simulé", list(PROFILES),
                       index=list(PROFILES).index(profiles[site]), key=f"profile-{site}")
    if profile != profiles[site]:
        profiles[site] = profile
        frame.loc[site] = PROFILES[profile]
    with st.expander("Ajuster les capteurs"):
        for key, label in SENSORS.items():
            frame.loc[site, key] = st.number_input(
                label, min_value=0. if key == "tool_wear_min" else .1,
                value=float(frame.loc[site, key]), step=.1 if key.endswith("_k") else 1.,
                key=f"{site}-{profile}-{key}")
    name = st.selectbox("Modèle prédictif", list(artifact["models"]))
    st.divider()
    st.subheader("Priorités")
    alpha = st.slider("α · Attente (min)", 0., 10., 1., .1)
    beta = st.slider("β · Carburant (L)", 0., 10., 1., .1)
    nominal, queues = [], []
    with st.expander("Cadences et files initiales"):
        st.caption("Une cadence nulle ferme le concasseur.")
        for i, s in enumerate(sites):
            left, right = st.columns(2)
            nominal.append(left.number_input(f"{s} · camions/h", 0, 60, 12))
            queues.append(right.number_input(f"{s} · en file", 0, 100, int(i == 0)))
    with st.expander("Trajets et consommation"):
        seed = st.number_input("Graine des distances", 0, 99999, 42)
        idle = st.number_input("Ralenti (L/h)", 0., 100., 6.)
        consumption = st.number_input("Trajet (L/km)", 0., 50., 2., .1)

st.title("Répartition des camions")
st.caption(f"Simulation AI4I  /  {count} camions  /  {len(sites)} concasseurs  /  {name}")
try:
    risk, effects, rates, distances, classic, optimal = simulate(
        artifact, name, frame, nominal, queues, count, seed,
        alpha=alpha, beta=beta, idle=idle, consumption=consumption, sites=sites)
except ValueError as error:
    st.warning(str(error))
    st.stop()

for i, col in enumerate(st.columns(len(sites))):
    with col.container(border=True):
        if not rates[i]:
            status = "Fermé"
        elif risk[i] >= .5:
            status = "Alerte"
        elif risk[i] >= .1:
            status = "Surveillance"
        else:
            status = "Normal"
        color = {"Alerte": "red", "Normal": "green", "Surveillance": "orange", "Fermé": "gray"}[status]
        st.markdown(f"**Concasseur {sites[i]}**  :{color}-badge[{status}]")
        st.metric("Risque de panne", f"{risk[i]:.2%}")
        st.progress(float(risk[i]))
        assigned = (optimal.Destination == sites[i]).sum()
        st.caption(f"{rates[i]:.1f} camions/h  ·  {queues[i]} en file  ·  {assigned} affectés")

overview, fleet, diagnosis = st.tabs(["Comparaison", "Plan de transport", "Diagnostic et modèles"])
with overview:
    changed = (classic.Destination != optimal.Destination).sum()
    st.subheader(f"{changed} sur {count} camions changent de destination")
    st.caption("Totaux MineOptima et écarts par rapport au concasseur ouvert le plus proche. "
               "Un écart négatif indique une baisse.")
    columns = ["Attente (min)", "Carburant (L)", "CO₂ (kg)", "Distance (km)", "Coût"]
    summary = pd.DataFrame({label: plan[columns].sum() for label, plan in
                            [("Classique", classic), ("MineOptima", optimal)]}).T
    for col, metric in zip(st.columns(5), columns):
        before, after = summary[metric]
        col.metric(metric, f"{after:.2f}", f"{after-before:+.2f}", delta_color="inverse")
    for col, metric in zip(st.columns(2), ["Camions", "Attente (min)"]):
        with col:
            st.markdown(f"**{metric} par concasseur**")
            compare_chart(metric, classic, optimal, sites)
    st.dataframe(summary.round(2), width="stretch")
    st.caption("Coût = α × minutes d’attente cumulées + β × litres. "
               "Les émissions sont estimées à 2,68 kg de CO₂ par litre.")
    with st.expander("Comment lire cette simulation ?"):
        st.write("Les camions arrivent en une vague. Chaque camion devant eux ajoute 60 / cadence minutes. "
                 "Le risque réduit la cadence nominale de 90 % × probabilité. Les trajets synthétiques "
                 "influent sur la consommation. Le modèle ignore les différences d’heure d’arrivée. "
                 "Les deux stratégies utilisent les mêmes routes, files et cadences.")
        st.warning("Exercice pédagogique sur données industrielles synthétiques. "
                   "Les probabilités ne sont pas validées sur des concasseurs réels.")

with fleet:
    plan = optimal.copy()
    plan.insert(1, "Classique", classic.Destination)
    plan = plan.rename(columns={"Destination": "MineOptima"})
    st.subheader("Destination de chaque camion")
    only_changes = st.checkbox("Afficher uniquement les réaffectations")
    shown = plan[plan.Classique != plan.MineOptima] if only_changes else plan
    st.dataframe(shown.round(2), hide_index=True, width="stretch")
    st.download_button("Télécharger le plan complet", plan.to_csv(index=False, sep=";", decimal=",",
                       float_format="%.3f").encode("utf-8-sig"), "mineoptima.csv", "text/csv")
    with st.expander("Distances de trajet (km)"):
        st.dataframe(pd.DataFrame(distances, index=plan.Camion, columns=sites), width="stretch")

with diagnosis:
    st.subheader("Relevés des capteurs")
    st.dataframe(frame.rename(columns=SENSORS), width="stretch")
    st.markdown("**Variation du risque en points de pourcentage**")
    st.caption("Une valeur positive indique la baisse du risque si ce capteur reprend sa médiane d’entraînement, "
               "les autres restant fixes. Ces effets ne s’additionnent pas et ne prouvent pas une cause.")
    st.dataframe(effects.round(2), width="stretch")
    for s in sites:
        if effects.loc[s].max() >= 1:
            st.write(f"{s} · Effet principal possible de **{effects.loc[s].idxmax()}** "
                     f"({effects.loc[s].max():.1f} points).")
    st.subheader("Évaluation sur AI4I")
    st.caption(f"{artifact['rows']} relevés retenus · {artifact['test']} en test "
               f"dont {artifact['failures']} pannes · seuil de classification 50 %")
    st.dataframe(pd.DataFrame(artifact["metrics"]).T.round(4), width="stretch")
    st.markdown("**Importance globale des variables · Random Forest**")
    st.bar_chart(pd.Series(artifact["importance"], name="Importance").sort_values(), horizontal=True, color="#008878")
    st.caption("Les seuils de surveillance (10 %) et d’alerte (50 %) sont illustratifs. "
               "AI4I ne fournit aucun délai avant panne.")
