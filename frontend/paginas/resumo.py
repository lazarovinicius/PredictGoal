
import pandas as pd
import streamlit as st

from html import escape
from componentes import escudo_html
from backend.collectors.football_api import api_get
from backend.preprocessing.team_names import normalize_team


@st.cache_data(ttl=86400, show_spinner=False)
def carregar_resumo(api_match_id):

    resposta = api_get(
        f"matches/{api_match_id}/stats"
    )

    return resposta["data"]


def formatar(valor, sufixo=""):

    if pd.isna(valor):
        return "—"

    return f"{float(valor):g}{sufixo}".replace(".", ",")


def linha_estatistica(nome, a, b, sufixo="", posse=False):

    barras = ""

    if pd.notna(a) and pd.notna(b):

        total = float(a) + float(b)

        pa = float(a) / total * 100 if total > 0 else 0
        pb = float(b) / total * 100 if total > 0 else 0

        if posse:

            barras = (
                '<div class="pg-r-posse">'
                f'<div style="width:{pa}%;background:#f5c518"></div>'
                f'<div style="width:{pb}%;background:#e5e7eb"></div>'
                '</div>'
            )

        else:

            cor_a = "#f5c518"
            cor_b = "#e5e7eb"

            barras = (
                '<div class="pg-r-barras">'
                '<div class="pg-r-trilho esquerda">'
                f'<div style="width:{pa}%;background:{cor_a}"></div>'
                '</div>'
                '<div class="pg-r-trilho">'
                f'<div style="width:{pb}%;background:{cor_b}"></div>'
                '</div>'
                '</div>'
            )

    return (
        '<div class="pg-r-metrica">'
        '<div class="pg-r-valores">'
        f'<span>{formatar(a, sufixo)}</span>'
        f'<span class="pg-r-label">{escape(nome)}</span>'
        f'<span>{formatar(b, sufixo)}</span>'
        '</div>'
        f'{barras}'
        '</div>'
    )


def exibir_resumo(partida):

    api_match_id = partida.get("api_match_id")

    if not api_match_id:
        st.info("Estatísticas indisponíveis.")
        return

    try:

        resposta = carregar_resumo(api_match_id)

        equipes = {
            normalize_team(item["club_name"]): item["stats"]
            for item in resposta.get("stats", [])
        }

    except Exception:

        st.warning("Não foi possível carregar as estatísticas.")
        return

    mandante = partida["mandante"]
    visitante = partida["visitante"]

    casa = equipes.get(mandante, {})
    fora = equipes.get(visitante, {})

    if not casa or not fora:
        st.info("Estatísticas ainda não disponíveis.")
        return

    metricas = [
        ("possession_pct", "Posse de bola", "%"),
        ("expected_goals", "Gols esperados (xG)", ""),
        ("big_chances", "Grandes chances", ""),
        ("shots_total", "Finalizações", ""),
        ("shots_on_target", "Finalizações no alvo", ""),
        ("shots_off_target", "Finalizações para fora", ""),
        ("shots_blocked", "Finalizações bloqueadas", ""),
        ("shots_inside_box", "Finalizações dentro da área", ""),
        ("hit_woodwork", "Bolas na trave", ""),
        ("saves", "Defesas do goleiro", ""),
        ("corners", "Escanteios", ""),
        ("fouls", "Faltas", ""),
        ("passes_total", "Total de passes", ""),
        ("passes_accurate", "Passes certos", ""),
        ("passes_accurate_pct", "Precisão dos passes", "%"),
        ("long_passes", "Lançamentos", ""),
        ("long_passes_accurate", "Lançamentos certos", ""),
        ("crosses", "Cruzamentos", ""),
        ("crosses_accurate", "Cruzamentos certos", ""),
        ("tackles", "Desarmes", ""),
        ("interceptions", "Interceptações", ""),
        ("clearances", "Cortes", ""),
        ("duels_won", "Duelos ganhos", ""),
        ("offsides", "Impedimentos", ""),
        ("free_kicks", "Tiros livres", ""),
        ("throw_ins", "Laterais", ""),
        ("goal_kicks", "Tiros de meta", ""),
        ("yellow_cards", "Cartões amarelos", ""),
        ("red_cards", "Cartões vermelhos", ""),
    ]

    conteudo = ""

    for campo, nome, sufixo in metricas:

        a = casa.get(campo)
        b = fora.get(campo)

        if pd.isna(a) and pd.isna(b):
            continue

        conteudo += linha_estatistica(
            nome,
            a,
            b,
            sufixo,
            posse=(campo == "possession_pct"),
        )

    if not conteudo:
        st.info("Nenhuma estatística disponível.")
        return

    
    st.html("""
    <style>

    .pg-r-card {
        background: #17191f;
        border: 1px solid #292c34;
        border-radius: 12px;
        padding: 20px;
        color: #f3f4f6;
        width: 100%;
        box-sizing: border-box;
    }

    .pg-r-titulo {
        text-align: center;
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 18px;
    }

    .pg-r-equipes {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        padding-bottom: 15px;
        margin-bottom: 18px;
        border-bottom: 1px solid #30333b;
    }

    .pg-r-equipe {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 13px;
        font-weight: 600;
        min-width: 0;
    }

    .pg-r-metrica {
        margin-bottom: 16px;
    }

    .pg-r-metrica:last-child {
        margin-bottom: 0;
    }

    .pg-r-valores {
        display: grid;
        grid-template-columns: 60px 1fr 60px;
        align-items: center;
        gap: 6px;
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 6px;
        font-variant-numeric: tabular-nums;
    }

    .pg-r-valores span:first-child {
        text-align: left;
        color: #f5c518;
    }

    .pg-r-valores span:last-child {
        text-align: right;
        color: #f3f4f6;
    }

    .pg-r-label {
        text-align: center;
        font-size: 13px;
        font-weight: 500;
        color: #d1d5db;
    }

    .pg-r-posse {
        display: flex;
        height: 12px;
        border-radius: 5px;
        overflow: hidden;
        background: #30333b;
    }

    .pg-r-barras {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
    }

    .pg-r-trilho {
        display: flex;
        height: 5px;
        background: #30333b;
        border-radius: 5px;
        overflow: hidden;
    }

    .pg-r-trilho.esquerda {
        justify-content: flex-end;
    }

    .pg-r-trilho > div {
        border-radius: 5px;
    }

    @media (max-width: 600px) {

        .pg-r-card {
            padding: 12px;
            border-radius: 10px;
        }

        .pg-r-titulo {
            font-size: 16px;
            margin-bottom: 14px;
        }

        .pg-r-equipe {
            font-size: 11px;
            gap: 5px;
        }

        .pg-r-equipes {
            margin-bottom: 14px;
            padding-bottom: 12px;
        }

        .pg-r-valores {
            grid-template-columns: 42px 1fr 42px;
            font-size: 14px;
        }

        .pg-r-label {
            font-size: 12px;
        }

        .pg-r-metrica {
            margin-bottom: 14px;
        }

        .pg-r-barras {
            gap: 6px;
        }

    }

    </style>
    """)


    st.html(
        '<div class="pg-r-card">'

        '<div class="pg-r-titulo">'
        'Visão geral da partida'
        '</div>'

        '<div class="pg-r-equipes">'

        '<div class="pg-r-equipe">'
        f'{escudo_html(mandante, 26, True)}'
        f'{escape(mandante)}'
        '</div>'

        '<div class="pg-r-equipe">'
        f'{escape(visitante)}'
        f'{escudo_html(visitante, 26, False)}'
        '</div>'

        '</div>'

        f'{conteudo}'

        '</div>'
    )

    st.caption("Fonte: Football API")
