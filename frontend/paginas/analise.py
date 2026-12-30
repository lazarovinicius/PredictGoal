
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

from paginas.resumo import (
    exibir_resumo,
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


finalizado = partida.get("status") == "finished"

opcoes = [
    "Estatísticas",
    "Probabilidades",
]

if finalizado:
    opcoes.insert(0, "Resumo")


aba = st.segmented_control(
    "Análise da partida",
    options=opcoes,
    default=opcoes[0],
    selection_mode="single",
    label_visibility="collapsed",
    key=f"aba_{partida['partida_id']}",
    width="stretch",
)


if aba == "Resumo":

    exibir_resumo(partida)

elif aba == "Estatísticas":

    exibir_estatisticas(partida)

elif aba == "Probabilidades":

    exibir_probabilidades_partida(partida)
