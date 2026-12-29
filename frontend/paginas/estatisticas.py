
from html import escape

import pandas as pd
import streamlit as st

import dados

from componentes import (
    COR_MANDANTE,
    COR_VISITANTE,
    comparacao,
    html,
    secao,
    escudo_html,
)


CSS_ESTATISTICAS = """
<style>

.pg-est-card {
    background: #1B1E25;
    border: 1px solid #30343D;
    border-radius: 12px;
    padding: 14px;
    min-width: 0;
    box-sizing: border-box;
}

.pg-est-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
}

.pg-est-equipe {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}

.pg-est-equipe img {
    flex-shrink: 0;
    object-fit: contain;
}

.pg-est-nome {
    font-size: 14px;
    font-weight: 700;
    line-height: 1.3;
}

.pg-est-contexto {
    font-size: 11px;
    color: #9CA3AF;
    margin-top: 3px;
}

.pg-est-divisor {
    height: 1px;
    background: #30343D;
    margin: 12px 0;
}

.pg-est-resultados {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    text-align: center;
    gap: 4px;
    margin: 12px 0;
}

.pg-est-resultados strong {
    display: block;
    font-size: 23px;
    line-height: 1.3;
}

.pg-est-resultados small {
    color: #9CA3AF;
    font-size: 10px;
}

.pg-est-linha {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 5px;
    margin: 7px 0;
    font-size: 12px;
    color: #9CA3AF;
}

.pg-est-linha strong {
    color: #F1F3F5;
    font-size: 14px;
}

.pg-est-barra {
    height: 5px;
    background: #30343D;
    border-radius: 8px;
    overflow: hidden;
    margin: 8px 0;
}

.pg-est-barra > div {
    height: 100%;
    background: #FACC15;
    border-radius: 8px;
}

/* FORMA RECENTE */

.pg-forma-equipe {
    padding: 8px 0;
}

.pg-forma-topo {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
}

.pg-forma-pontos {
    color: #9CA3AF;
    font-size: 11px;
    white-space: nowrap;
}

.pg-forma-resultados {
    display: flex;
    gap: 5px;
}

.pg-forma-item {
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1;
    max-width: 34px;
    aspect-ratio: 1;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
    color: white;
}

.pg-forma-legenda {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 15px;
    font-size: 11px;
    margin-top: 12px;
}

/* PARTIDAS */

.pg-historico-liga {
    color: #FACC15;
    font-size: 13px;
    font-weight: 700;
    padding: 12px 0;
}

.pg-historico-jogo {
    display: grid;
    grid-template-columns: 65px minmax(0, 1fr) 26px;
    align-items: center;
    gap: 12px;
    padding: 12px 0;
    border-bottom: 1px solid #30343D;
}

.pg-historico-jogo:last-child {
    border-bottom: none;
}

.pg-historico-data {
    text-align: center;
    color: #9CA3AF;
    font-size: 11px;
    line-height: 1.5;
    border-right: 1px solid #30343D;
    padding-right: 6px;
}

.pg-historico-times {
    display: flex;
    flex-direction: column;
    gap: 7px;
    min-width: 0;
}

.pg-historico-time {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    min-width: 0;
}

.pg-historico-time img {
    flex-shrink: 0;
}

.pg-historico-nome {
    flex: 1;
    min-width: 0;
    overflow-wrap: break-word;
}

.pg-historico-gol {
    font-size: 15px;
    font-weight: 700;
    min-width: 18px;
    text-align: center;
}

.pg-historico-status {
    width: 25px;
    height: 25px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 12px;
    font-weight: 700;
}

.pg-historico-resumo {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    text-align: center;
    gap: 8px;
    margin: 10px 0;
}

.pg-historico-resumo > div {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
}

.pg-historico-resumo strong {
    font-size: 24px;
}

.pg-historico-resumo small {
    font-size: 11px;
    color: #9CA3AF;
}

.pg-historico-barra {
    display: flex;
    height: 5px;
    border-radius: 8px;
    overflow: hidden;
    margin: 14px 0;
}

.pg-historico-titulo {
    text-align: center;
    color: #9CA3AF;
    font-size: 12px;
    margin: 8px 0 12px;
}

@media (max-width: 640px) {

    .pg-est-card {
        padding: 10px;
    }

    .pg-est-grid {
        gap: 8px;
    }

    .pg-est-equipe {
        gap: 6px;
    }

    .pg-est-nome {
        font-size: 12px;
    }

    .pg-est-contexto {
        font-size: 10px;
    }

    .pg-est-resultados strong {
        font-size: 20px;
    }

    .pg-est-linha {
        font-size: 11px;
    }

    .pg-forma-item {
        font-size: 11px;
    }

    .pg-historico-jogo {
        grid-template-columns: 55px minmax(0, 1fr) 25px;
        gap: 8px;
    }

    .pg-historico-time {
        font-size: 12px;
    }

}

</style>
"""


CORES_RESULTADOS = {
    "V": "#15803D",
    "E": "#62656F",
    "D": "#B91C1C",
}


def cartao_casa_fora(nome, onde, d, casa):

    jogos = int(d["jogos"])
    vitorias = int(d["vitorias"])
    empates = int(d["empates"])
    derrotas = int(d["derrotas"])

    aproveitamento = (
        (vitorias * 3 + empates) / (jogos * 3) * 100
        if jogos
        else 0
    )

    percentual = (
        f"{aproveitamento:.1f}%".replace(".", ",")
        if jogos
        else "—"
    )

    gm = int(d["gols_marcados"])
    gs = int(d["gols_sofridos"])

    return (
        '<div class="pg-est-card">'

        '<div class="pg-est-equipe">'
        f'{escudo_html(nome, 34, casa)}'

        '<div>'
        f'<div class="pg-est-nome">{escape(nome)}</div>'
        '<div class="pg-est-contexto">'
        f'{escape(onde)} · {jogos} jogos'
        '</div>'
        '</div>'

        '</div>'

        '<div class="pg-est-divisor"></div>'

        '<div class="pg-est-resultados">'

        '<div>'
        f'<strong style="color:#22C55E">{vitorias}</strong>'
        '<small>Vitórias</small>'
        '</div>'

        '<div>'
        f'<strong style="color:#9CA3AF">{empates}</strong>'
        '<small>Empates</small>'
        '</div>'

        '<div>'
        f'<strong style="color:#EF4444">{derrotas}</strong>'
        '<small>Derrotas</small>'
        '</div>'

        '</div>'

        '<div class="pg-est-linha">'
        '<span>Aproveit.</span>'
        f'<strong style="color:#FACC15">{percentual}</strong>'
        '</div>'

        '<div class="pg-est-barra">'
        f'<div style="width:{aproveitamento:.2f}%"></div>'
        '</div>'

        '<div class="pg-est-divisor"></div>'

        '<div class="pg-est-linha">'
        '<span>Gols marcados</span>'
        f'<strong>{gm}</strong>'
        '</div>'

        '<div class="pg-est-linha">'
        '<span>Gols sofridos</span>'
        f'<strong>{gs}</strong>'
        '</div>'

        '</div>'
    )


def forma_equipe(time_, quantidade, casa):

    nome = time_["nome"]

    resultados = time_[
        f"ultimos_{quantidade}"
    ]

    pontos = sum(
        {"V": 3, "E": 1}.get(r, 0)
        for r in resultados
    )

    possiveis = len(resultados) * 3

    itens = ""

    for resultado in resultados:

        cor = CORES_RESULTADOS.get(
            resultado,
            "#62656F",
        )

        itens += (
            '<div class="pg-forma-item" '
            f'style="background:{cor}">'
            f'{escape(resultado)}'
            '</div>'
        )

    if not itens:
        itens = '<small>Sem jogos disponíveis.</small>'

    return (
        '<div class="pg-forma-equipe">'

        '<div class="pg-forma-topo">'

        '<div class="pg-est-equipe">'
        f'{escudo_html(nome, 28, casa)}'
        f'<span class="pg-est-nome">{escape(nome)}</span>'
        '</div>'

        '<div class="pg-forma-pontos">'
        f'{pontos} de {possiveis} pontos'
        '</div>'

        '</div>'

        '<div class="pg-forma-resultados">'
        f'{itens}'
        '</div>'

        '</div>'
    )


def exibir_forma_recente(mandante, visitante, partida_id):

    secao("Forma recente")

    with st.container(border=True):

        quantidade = st.segmented_control(
            "Quantidade de jogos",
            options=[5, 10],
            default=5,
            format_func=lambda n: f"Últimos {n}",
            selection_mode="single",
            label_visibility="collapsed",
            width="stretch",
            key=f"forma_{partida_id}",
        )

        quantidade = quantidade or 5

        html(
            forma_equipe(mandante, quantidade, True)
            + '<div class="pg-est-divisor"></div>'
            + forma_equipe(visitante, quantidade, False)

            + '<div class="pg-forma-legenda">'
            + '<span style="color:#22C55E">V · Vitória</span>'
            + '<span style="color:#9CA3AF">E · Empate</span>'
            + '<span style="color:#EF4444">D · Derrota</span>'
            + '</div>'
        )

        st.caption(
            "Da partida mais recente para a mais antiga."
        )


def resumo_confrontos(confrontos, nome_m, nome_v):

    vm = ve = vv = 0

    for _, jogo in confrontos.iterrows():

        gm = int(jogo["gols_mandante"])
        gv = int(jogo["gols_visitante"])

        if gm == gv:
            ve += 1

        else:

            vencedor = (
                jogo["mandante"]
                if gm > gv
                else jogo["visitante"]
            )

            if vencedor == nome_m:
                vm += 1

            elif vencedor == nome_v:
                vv += 1

    total = len(confrontos)

    if total == 0:
        return ""

    return (
        '<div class="pg-historico-titulo">'
        f'Últimos {total} confrontos diretos'
        '</div>'

        '<div class="pg-historico-resumo">'

        '<div>'
        f'{escudo_html(nome_m, 34, True)}'
        f'<strong style="color:#FACC15">{vm}</strong>'
        '<small>Vitórias</small>'
        '</div>'

        '<div>'
        '<div style="height:34px"></div>'
        f'<strong>{ve}</strong>'
        '<small>Empates</small>'
        '</div>'

        '<div>'
        f'{escudo_html(nome_v, 34, False)}'
        f'<strong>{vv}</strong>'
        '<small>Vitórias</small>'
        '</div>'

        '</div>'

        '<div class="pg-historico-barra">'

        f'<div style="width:{vm/total*100}%;'
        'background:#FACC15"></div>'

        f'<div style="width:{ve/total*100}%;'
        'background:#71717A"></div>'

        f'<div style="width:{vv/total*100}%;'
        'background:#F1F3F5"></div>'

        '</div>'
    )


def linha_partida(jogo, equipe=None):

    casa = jogo["mandante"]
    fora = jogo["visitante"]

    gm = int(jogo["gols_mandante"])
    gv = int(jogo["gols_visitante"])

    data = pd.to_datetime(
        jogo["data"]
    ).strftime("%d/%m/%y")

    status = ""

    if equipe is not None:

        feitos, sofridos = (
            (gm, gv)
            if casa == equipe
            else (gv, gm)
        )

        resultado = (
            "V" if feitos > sofridos
            else "E" if feitos == sofridos
            else "D"
        )

        status = (
            '<div class="pg-historico-status" '
            f'style="background:{CORES_RESULTADOS[resultado]}">'
            f'{resultado}'
            '</div>'
        )

    else:

        status = (
            '<div style="color:#9CA3AF;'
            'font-size:10px;text-align:center">FT</div>'
        )

    cor_casa = (
        "#9CA3AF" if gm < gv else "#F1F3F5"
    )

    cor_fora = (
        "#9CA3AF" if gv < gm else "#F1F3F5"
    )

    return (
        '<div class="pg-historico-jogo">'

        '<div class="pg-historico-data">'
        f'{data}<br>Finalizado'
        '</div>'

        '<div class="pg-historico-times">'

        '<div class="pg-historico-time">'
        f'{escudo_html(casa, 23, True)}'

        '<span class="pg-historico-nome" '
        f'style="color:{cor_casa}">'
        f'{escape(casa)}'
        '</span>'

        f'<span class="pg-historico-gol">{gm}</span>'
        '</div>'

        '<div class="pg-historico-time">'
        f'{escudo_html(fora, 23, False)}'

        '<span class="pg-historico-nome" '
        f'style="color:{cor_fora}">'
        f'{escape(fora)}'
        '</span>'

        f'<span class="pg-historico-gol">{gv}</span>'
        '</div>'

        '</div>'

        f'{status}'

        '</div>'
    )


def exibir_historico(stats, partida_id):

    mandante = stats["mandante"]
    visitante = stats["visitante"]

    nome_m = mandante["nome"]
    nome_v = visitante["nome"]

    secao("Partidas")

    with st.container(border=True):

        filtro = st.segmented_control(
            "Selecionar histórico",
            options=["mandante", "h2h", "visitante"],
            default="h2h",
            format_func=lambda item: {
                "mandante": nome_m,
                "h2h": "H2H",
                "visitante": nome_v,
            }[item],
            selection_mode="single",
            label_visibility="collapsed",
            width="stretch",
            key=f"historico_{partida_id}",
        )

        filtro = filtro or "h2h"

        equipe = None

        if filtro == "mandante":

            equipe = nome_m
            jogos = mandante["partidas_recentes"].copy()

        elif filtro == "visitante":

            equipe = nome_v
            jogos = visitante["partidas_recentes"].copy()

        else:

            jogos = stats["confrontos_diretos"].copy()

        if jogos.empty:
            st.info("Nenhuma partida disponível.")
            return

        jogos = jogos.sort_values(
            "data",
            ascending=False,
        )

        if filtro == "h2h":

            html(
                resumo_confrontos(
                    jogos,
                    nome_m,
                    nome_v,
                )
            )

        else:

            html(
                '<div class="pg-historico-titulo">'
                f'Últimos {len(jogos)} jogos de '
                f'{escape(equipe)}'
                '</div>'
            )

        linhas = ""
        liga_anterior = None

        for _, jogo in jogos.iterrows():

            liga = jogo["campeonato"]

            if liga != liga_anterior:

                linhas += (
                    '<div class="pg-historico-liga">'
                    f'{escape(liga)}'
                    '</div>'
                )

                liga_anterior = liga

            linhas += linha_partida(
                jogo,
                equipe,
            )

        html(linhas)


def exibir_estatisticas(partida):

    partida_id = partida["partida_id"]

    stats = dados.estatisticas_partida(
        partida_id
    )

    mandante = stats["mandante"]
    visitante = stats["visitante"]

    st.html(CSS_ESTATISTICAS)

    # FORMA RECENTE

    exibir_forma_recente(
        mandante,
        visitante,
        partida_id,
    )

    # ATAQUE E DEFESA

    secao(
        "Ataque e defesa",
        "Médias por jogo nos últimos 10 jogos"
    )

    comparacao(
        mandante["nome"],
        visitante["nome"],
        [
            (
                "Gols marcados",
                mandante["gols_marcados_media"],
                visitante["gols_marcados_media"],
                True,
            ),
            (
                "Gols sofridos",
                mandante["gols_sofridos_media"],
                visitante["gols_sofridos_media"],
                False,
            ),
            (
                "Finalizações",
                mandante["finalizacoes_media"],
                visitante["finalizacoes_media"],
                True,
            ),
            (
                "Finalizações no alvo",
                mandante["finalizacoes_no_alvo_media"],
                visitante["finalizacoes_no_alvo_media"],
                True,
            ),
            (
                "Posse de bola (%)",
                mandante["posse_media"],
                visitante["posse_media"],
                True,
            ),
            (
                "Escanteios",
                mandante["escanteios_media"],
                visitante["escanteios_media"],
                True,
            ),
            (
                "Jogos sem sofrer gol",
                mandante["jogos_sem_sofrer_gol"],
                visitante["jogos_sem_sofrer_gol"],
                True,
            ),
        ],
    )

    # CASA E FORA

    secao("Casa e fora")

    html(
        '<div class="pg-est-grid">'

        + cartao_casa_fora(
            mandante["nome"],
            "Em casa",
            mandante["como_mandante"],
            True,
        )

        + cartao_casa_fora(
            visitante["nome"],
            "Fora de casa",
            visitante["como_visitante"],
            False,
        )

        + '</div>'
    )

    # PARTIDAS E CONFRONTOS DIRETOS

    exibir_historico(
        stats,
        partida_id,
    )
