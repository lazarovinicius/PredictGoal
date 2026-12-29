import streamlit as st

st.title("Central de futebol")

st.caption(
    "Acompanhe as partidas, compare equipes "
    "e explore as previsões do PredictGoal."
)

from paginas.partidas import exibir_partidas

exibir_partidas("inicio")