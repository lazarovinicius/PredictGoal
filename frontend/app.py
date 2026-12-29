"""PredictGoal - Sistema Inteligente de Analise e Previsao de Futebol."""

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
        "Ambiente de demonstracao academica. "
        "Dados da temporada atual provisorios."
    )

paginas = st.navigation(
    [
        st.Page(
            "paginas/inicio.py",
            title="Início",
            default=True,
        ),
        st.Page(
            "paginas/partidas.py",
            title="Partidas",
        ),
        st.Page(
            "paginas/estatisticas.py",
            title="Estatísticas",
        ),
        st.Page(
            "paginas/probabilidades.py",
            title="Probabilidades",
        ),
    ],
    position="top",
)

paginas.run()