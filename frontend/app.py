"""PredictGoal - Sistema Inteligente de Análise de Futebol."""

import sys
from pathlib import Path

import streamlit as st

PASTA = Path(__file__).resolve().parent

if str(PASTA.parent) not in sys.path:
    sys.path.insert(0, str(PASTA.parent))

if str(PASTA) not in sys.path:
    sys.path.insert(0, str(PASTA))

from componentes import aplicar_estilo
from dados import DADOS_ATUAIS_PROVISORIOS


st.set_page_config(
    page_title="PredictGoal",
    page_icon=str(PASTA / "assets" / "icone.svg"),
    layout="wide",
)

st.logo(
    str(PASTA / "assets" / "logo.svg"),
    size="large",
)

aplicar_estilo()

if DADOS_ATUAIS_PROVISORIOS:
    st.warning(
        "Ambiente de demonstração acadêmica. "
        "Dados da temporada atual provisórios."
    )

inicio = st.Page(
    "paginas/inicio.py",
    title="Início",
    default=True,
)

partidas = st.Page(
    "paginas/partidas.py",
    title="Partidas",
)

analise = st.Page(
    "paginas/analise.py",
    title="Análise da partida",
    visibility="hidden",
)

paginas = st.navigation(
    [inicio, partidas, analise],
    position="top",
)

try:
    paginas.run()

except RuntimeError as erro:

    if (
        "Limite de consultas" in str(erro)
        or "temporariamente" in str(erro)
    ):
        st.warning(
            "Os dados de futebol estão temporariamente "
            "indisponíveis. Tente novamente mais tarde."
        )
        st.stop()

    raise