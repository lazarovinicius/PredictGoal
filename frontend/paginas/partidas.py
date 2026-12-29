from datetime import date, timedelta
from html import escape

import streamlit as st

import dados

from componentes import (
    CHAVE_PARTIDA,
    aviso_dados_falsos,
    html,
    rotulo_dia,
    escudo_html,
    formatar_hora,
)


st.title("Partidas")

aviso_dados_falsos()

hoje = date.today()

f1, f2 = st.columns([1, 2])

periodo = f1.date_input(
    "Período",
    value=(
        hoje,
        hoje + timedelta(days=7),
    ),
    format="DD/MM/YYYY",
)

campeonatos = f2.multiselect(
    "Campeonatos",
    dados.listar_campeonatos(),
    placeholder="Todos os campeonatos",
)

if not isinstance(periodo, tuple) or len(periodo) != 2:

    st.info(
        "Escolha a data final do período."
    )

    st.stop()

inicio, fim = periodo

partidas = dados.listar_partidas(
    inicio,
    fim,
    campeonatos or None,
)

if partidas.empty:

    st.warning(
        "Nenhuma partida nesse período."
    )

    st.stop()

st.caption(
    f"{len(partidas)} partidas "
    f"de {inicio:%d/%m} a {fim:%d/%m}"
)


def _analisar(partida_id):

    st.session_state[
        CHAVE_PARTIDA
    ] = partida_id


for dia, jogos_do_dia in partidas.groupby(
    "data",
    sort=True,
):

    destaque = (
        "<b>HOJE</b>"
        if dia == hoje
        else ""
    )

    html(
        f'<div class="pg-dia">'
        f'{destaque}{rotulo_dia(dia)}/{dia:%Y}'
        f'</div>'
    )

    for _, jogo in jogos_do_dia.iterrows():

        with st.container(border=True):

            c_hora, c_jogo, c_liga, c_botao = (
                st.columns(
                    [0.8, 4.2, 2, 1.3],
                    vertical_alignment="center",
                )
            )

            with c_hora:

                hora = formatar_hora(
                    jogo["hora"]
                )

                html(
                    f'<span class="pg-hora-lista">'
                    f'{escape(hora)}</span>'
                )

            with c_jogo:

                html(
                    f'<div class="pg-jogo">'
                    f'{escudo_html(jogo["mandante"], 36, True)}'
                    f'{escape(jogo["mandante"])} '
                    f'<span class="x">×</span> '
                    f'{escape(jogo["visitante"])}'
                    f'{escudo_html(jogo["visitante"], 36, False)}'
                    f'</div>'
                )

            with c_liga:

                html(
                    f'<span class="pg-liga">'
                    f'{escape(jogo["campeonato"])}'
                    f'</span>'
                )

            if c_botao.button(
                "Analisar",
                key=f"analisar-{jogo['partida_id']}",
                icon=":material/arrow_forward:",
                icon_position="right",
                width="stretch",
                on_click=_analisar,
                args=(jogo["partida_id"],),
            ):

                st.switch_page(
                    "paginas/estatisticas.py"
                )