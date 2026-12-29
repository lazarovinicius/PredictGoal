import streamlit as st

from componentes import (
    selecionar_partida,
    placar_partida,
)

from paginas.estatisticas import (
    exibir_estatisticas,
)

from paginas.probabilidades import (
    exibir_probabilidades_partida,
)


if st.button(
    "Voltar às partidas",
    icon=":material/arrow_back:",
    type="tertiary",
):
    st.switch_page("paginas/partidas.py")


partida = selecionar_partida()

if partida is None:
    st.stop()


placar_partida(partida)


aba = st.segmented_control(
    "Análise da partida",
    options=[
        "Estatísticas",
        "Probabilidades",
    ],
    default="Estatísticas",
    selection_mode="single",
    label_visibility="collapsed",
    key=f"aba_{partida['partida_id']}",
    width="stretch",
)


if aba == "Estatísticas":

    exibir_estatisticas(partida)

elif aba == "Probabilidades":

    exibir_probabilidades_partida(partida)