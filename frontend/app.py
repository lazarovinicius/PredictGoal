"""PredictGoal: ponto de entrada da interface web.

Rode a partir da raiz do repositório:
    streamlit run frontend/app.py
"""

import sys
from pathlib import Path

import streamlit as st

PASTA = Path(__file__).resolve().parent

# Deixa o pacote ``backend`` importável quando for ligado ao frontend.
if str(PASTA.parent) not in sys.path:
    sys.path.append(str(PASTA.parent))

from componentes import aplicar_estilo  # noqa: E402

st.set_page_config(
    page_title="PredictGoal",
    page_icon=str(PASTA / "assets" / "icone.svg"),
    layout="wide",
)
st.logo(str(PASTA / "assets" / "logo.svg"), size="large")
aplicar_estilo()

paginas = st.navigation(
    [
        st.Page("paginas/inicio.py", title="Início", default=True),
        st.Page("paginas/partidas.py", title="Partidas"),
        st.Page("paginas/estatisticas.py", title="Estatísticas"),
        st.Page("paginas/probabilidades.py", title="Probabilidades"),
    ],
    position="top",
)
paginas.run()
