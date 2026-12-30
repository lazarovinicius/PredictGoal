from datetime import date, timedelta
from html import escape

import streamlit as st
import pandas as pd

import dados

from componentes import (
    CHAVE_PARTIDA,
    escudo_html,
    formatar_hora,
    html,
    rotulo_dia,
)


def exibir_partidas(prefixo):

    hoje = date.today()

    lateral, principal = st.columns(
        [1, 3.5],
        gap="medium",
    )


    with lateral:

        with st.expander("Campeonatos", expanded=False):

            campeonatos = st.multiselect(
                "Competições",
                dados.listar_campeonatos(),
                default=dados.listar_campeonatos(),
                key=f"{prefixo}_ligas",
                label_visibility="collapsed",
            )

        with st.expander("Calendário", expanded=False):

            dia = st.date_input(
                "Data",
                value=hoje,
                format="DD/MM/YYYY",
                key=f"{prefixo}_data",
                label_visibility="collapsed",
            )

            periodo = st.toggle(
                "Próximos 7 dias",
                key=f"{prefixo}_periodo",
            )



    with principal:

        pesquisa = st.text_input(
            "Pesquisar",
            placeholder="Pesquisar um time...",
            key=f"{prefixo}_busca",
            label_visibility="collapsed",
        )

        dias = [
            dia + timedelta(days=i)
            for i in range(-3, 4)
        ]

        selecionado = st.segmented_control(
            "Calendário rápido",
            options=dias,
            default=dia,
            format_func=lambda d: (
                "Hoje"
                if d == hoje
                else rotulo_dia(d)
            ),
            key=f"{prefixo}_dias_{dia}",
            label_visibility="collapsed",
            width="stretch",
        )

        inicio = selecionado or dia

        fim = (
            inicio + timedelta(days=6)
            if periodo
            else inicio
        )

        partidas = dados.listar_partidas(
            inicio,
            fim,
            campeonatos or None,
        )

        if pesquisa.strip():

            termo = pesquisa.strip()

            filtro = (
                partidas["mandante"].str.contains(
                    termo,
                    case=False,
                    regex=False,
                    na=False,
                )
                |
                partidas["visitante"].str.contains(
                    termo,
                    case=False,
                    regex=False,
                    na=False,
                )
            )

            partidas = partidas[filtro]

        if partidas.empty:

            st.info("Nenhuma partida encontrada.")
            return

        st.caption(
            f"{len(partidas)} partidas encontradas"
        )

        grupos = partidas.groupby(
            ["data", "campeonato"],
            sort=True,
        )

        for (data_jogo, liga), jogos in grupos:

            with st.container(border=True):

                html(
                    f'<div class="pg-v2-liga">'
                    f'{escape(liga)}</div>'
                )

                st.caption(rotulo_dia(data_jogo))

                for _, jogo in jogos.iterrows():

                    partida_id = jogo["partida_id"]

                    chave = (
                        f"pg_match_{prefixo}_"
                        f"{partida_id}"
                    )

                    with st.container(key=chave):


                        hora = formatar_hora(jogo["hora"])

                        mandante = jogo["mandante"]
                        visitante = jogo["visitante"]

                        gols_mandante = jogo.get("gols_mandante")
                        gols_visitante = jogo.get("gols_visitante")

                        finalizado = (
                            jogo.get("status") == "finished"
                            and pd.notna(gols_mandante)
                            and pd.notna(gols_visitante)
                        )

                        situacao = (
                            "Finalizado" if finalizado else hora
                        )

                        placar_mandante = ""
                        placar_visitante = ""

                        if finalizado:

                            placar_mandante = (
                                '<span style="margin-left:auto;'
                                'font-weight:700;">'
                                f'{int(gols_mandante)}</span>'
                            )

                            placar_visitante = (
                                '<span style="margin-left:auto;'
                                'font-weight:700;">'
                                f'{int(gols_visitante)}</span>'
                            )

                        html(
                            '<div class="pg-match-row">'

                            '<div class="pg-match-hour">'
                            f'{escape(situacao)}'
                            '</div>'

                            '<div class="pg-match-teams" '
                            'style="flex:1;min-width:0;">'

                            '<div class="pg-v2-time">'
                            f'{escudo_html(mandante, 24, True)}'
                            f'{escape(mandante)}'
                            f'{placar_mandante}'
                            '</div>'

                            '<div class="pg-v2-time">'
                            f'{escudo_html(visitante, 24, False)}'
                            f'{escape(visitante)}'
                            f'{placar_visitante}'
                            '</div>'

                            '</div>'

                            '<div class="pg-match-arrow">'
                            '&#8250;'
                            '</div>'

                            '</div>'
                        )


                        if st.button(
                            f"Abrir {mandante} x {visitante}",
                            key=f"abrir_{chave}",
                            width="stretch",
                        ):

                            st.session_state[
                                CHAVE_PARTIDA
                            ] = partida_id

                            st.switch_page(
                                "paginas/analise.py"
                            )


if __name__ == "__main__":

    st.title("Partidas")

    exibir_partidas("partidas")