"""Componentes visuais reutilizados pelas telas."""

from __future__ import annotations

import unicodedata
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

import dados
import base64
from pathlib import Path
from functools import lru_cache

# Paleta -----------------------------------------------------------------
FUNDO = "#0B0B0C"
SUPERFICIE = "#161618"
BORDA = "#2A2A2E"
TEXTO = "#F4F4F5"
TEXTO_SUAVE = "#A1A1AA"
AMARELO = "#FACC15"

COR_MANDANTE = AMARELO
COR_EMPATE = "#52525B"
COR_VISITANTE = TEXTO
COR_CONTRA = "#F43F5E"

_CORES_FORMA = {"V": "#15803D", "E": "#52525B", "D": "#B91C1C"}
_NOMES_FORMA = {"V": "Vitória", "E": "Empate", "D": "Derrota"}
_DIAS_SEMANA = ["SEG", "TER", "QUA", "QUI", "SEX", "SÁB", "DOM"]

CHAVE_PARTIDA = "partida_id"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Barlow:wght@400;500;600;700&display=swap');

:root {
  --pg-amarelo: #FACC15; --pg-borda: #2A2A2E; --pg-sup: #161618;
  --pg-suave: #A1A1AA; --pg-texto: #F4F4F5;
  --pg-cond: 'Barlow Condensed', 'Arial Narrow', sans-serif;
}
.block-container { padding-top: 2.5rem; max-width: 1200px; }
h1, h2, h3 { text-transform: uppercase; letter-spacing: 0.01em; }
[data-testid="stMetricValue"] { font-family: var(--pg-cond); font-variant-numeric: tabular-nums; }
[data-testid="stMetricLabel"] p { text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.78rem; color: var(--pg-suave); }
.stButton button, .stPageLink a { transition: background-color .15s, border-color .15s, color .15s; }
.stButton button:hover { border-color: var(--pg-amarelo); color: var(--pg-amarelo); }
.stButton button[kind="primary"] { color: #0B0B0C; font-weight: 700; }
.stButton button[kind="primary"]:hover { color: #0B0B0C; background: #FDE047; }
:focus-visible { outline: 2px solid var(--pg-amarelo) !important; outline-offset: 2px; }

/* Seções: barra amarela + título condensado */
.pg-secao { display: flex; align-items: baseline; gap: .4rem 1rem; flex-wrap: wrap; margin: 2.5rem 0 1rem; }
.pg-secao h3, .stMarkdown .pg-secao h3 {
  font-family: var(--pg-cond) !important; font-size: 1.75rem !important; font-weight: 800 !important;
  color: var(--pg-texto) !important; margin: 0 !important; padding: 0 0 0 .7rem !important;
  border-left: 6px solid var(--pg-amarelo); line-height: 1.05 !important;
}
.pg-secao-leg { color: var(--pg-suave); font-size: .9rem; }

/* Rótulo pequeno em caixa alta */
.pg-rotulo { font-size: .75rem; letter-spacing: .12em; text-transform: uppercase; color: var(--pg-suave); font-weight: 600; }

/* Placar da partida */
.pg-placar { border: 1px solid var(--pg-borda); background: var(--pg-sup); margin: .5rem 0 1rem; }
.pg-placar-topo {
  display: flex; justify-content: space-between; padding: .45rem 1rem;
  background: var(--pg-amarelo); color: #0B0B0C; font-family: var(--pg-cond);
  font-weight: 800; letter-spacing: .08em; text-transform: uppercase; font-size: .95rem;
}
.pg-placar-linha { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; padding: 1.4rem 1rem 1.1rem; gap: 1rem; }
.pg-time { display: flex; align-items: center; gap: .9rem; min-width: 0; }
.pg-time.fora { flex-direction: row-reverse; text-align: right; }
.pg-sigla {
  font-family: var(--pg-cond); font-weight: 800; font-size: 1.15rem; letter-spacing: .04em;
  width: 3.4rem; height: 3.4rem; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.pg-time.casa .pg-sigla { background: var(--pg-amarelo); color: #0B0B0C; }
.pg-time.fora .pg-sigla { background: var(--pg-texto); color: #0B0B0C; }
.pg-nome { font-family: var(--pg-cond); font-weight: 800; font-size: clamp(1.5rem, 3.2vw, 2.6rem); text-transform: uppercase; line-height: 1; overflow-wrap: anywhere; }
.pg-hora { font-family: var(--pg-cond); font-weight: 800; font-size: 1.8rem; padding: .2rem .8rem; border: 1px solid var(--pg-borda); font-variant-numeric: tabular-nums; }
.pg-placar-rodape { padding: 0 1rem .9rem; color: var(--pg-suave); font-size: .88rem; text-align: center; }

/* Forma V/E/D */
.pg-forma { display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: .35rem; }
.pg-forma span {
  width: 28px; height: 28px; color: #fff; font-family: var(--pg-cond); font-weight: 800; font-size: .95rem;
  display: inline-flex; align-items: center; justify-content: center;
}

/* Comparação estilo transmissão */
.pg-comp { border-top: 1px solid var(--pg-borda); }
.pg-comp-linha { display: grid; grid-template-columns: 4.5rem 1fr minmax(9rem, 14rem) 1fr 4.5rem; align-items: center; gap: .75rem; padding: .6rem 0; border-bottom: 1px solid var(--pg-borda); }
.pg-comp-valor { font-family: var(--pg-cond); font-weight: 800; font-size: 1.35rem; font-variant-numeric: tabular-nums; }
.pg-comp-valor.casa { text-align: right; }
.pg-comp-rotulo { text-align: center; font-size: .82rem; text-transform: uppercase; letter-spacing: .06em; color: var(--pg-suave); }
.pg-comp-barra { height: 8px; background: #1F1F22; display: flex; }
.pg-comp-barra.casa { justify-content: flex-end; }
.pg-comp-barra i { display: block; height: 100%; }
.pg-comp-pior { color: #71717A; }
.pg-comp-cab { display: grid; grid-template-columns: 1fr 1fr; padding-bottom: .5rem; font-family: var(--pg-cond); font-weight: 800; font-size: 1.1rem; text-transform: uppercase; }
.pg-comp-cab span:last-child { text-align: right; }

/* Probabilidades */
.pg-probs { display: grid; grid-template-columns: repeat(3, 1fr); border: 1px solid var(--pg-borda); }
.pg-prob { padding: 1rem 1.1rem 1.1rem; border-top: 6px solid; }
.pg-prob + .pg-prob { border-left: 1px solid var(--pg-borda); }
.pg-prob-valor { font-family: var(--pg-cond); font-weight: 800; font-size: clamp(2.4rem, 5.5vw, 4rem); line-height: 1; font-variant-numeric: tabular-nums; }
.pg-tag { display: inline-block; margin-left: .5rem; padding: .05rem .4rem; background: var(--pg-texto); color: #0B0B0C; font-size: .68rem; letter-spacing: .1em; font-weight: 700; }
.pg-destaque { border-left: 6px solid var(--pg-amarelo); background: var(--pg-sup); padding: .85rem 1rem; margin-top: 1rem; font-size: 1.05rem; }
.pg-barra-prob { display: flex; height: 14px; margin-top: .75rem; }
.pg-barra-prob i { display: block; height: 100%; }

/* Linha de partida na listagem */
.pg-jogo { display: flex; align-items: center; gap: .6rem; font-family: var(--pg-cond); font-weight: 700; font-size: 1.25rem; text-transform: uppercase; flex-wrap: wrap; }
.pg-jogo .pg-mini { font-size: .8rem; font-weight: 800; padding: .15rem .35rem; color: #0B0B0C; }
.pg-jogo .x { color: var(--pg-suave); font-weight: 600; }
.stMarkdown p:has(> .pg-hora-lista), .stMarkdown p:has(> .pg-liga) { margin: 0; }
.pg-hora-lista { font-family: var(--pg-cond); font-weight: 800; font-size: 1.35rem; font-variant-numeric: tabular-nums; }
.pg-liga { font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; color: var(--pg-suave); }
.pg-dia { font-family: var(--pg-cond); font-weight: 800; font-size: 1.25rem; letter-spacing: .06em; margin: 1.6rem 0 .5rem; text-transform: uppercase; }
.pg-dia b { background: var(--pg-amarelo); color: #0B0B0C; padding: .05rem .45rem; margin-right: .5rem; }

/* Página inicial */
.pg-hero { padding: 2.5rem 0 1rem; }
.pg-hero h1 {
  font-family: var(--pg-cond); font-weight: 800; font-size: clamp(3rem, 8vw, 6.5rem);
  line-height: .9; margin: 0; padding: 0; letter-spacing: -.01em;
}
.pg-hero h1 em { font-style: normal; color: var(--pg-amarelo); }
.pg-hero p { color: var(--pg-suave); font-size: 1.15rem; max-width: 36rem; margin-top: 1.2rem; }
.pg-passo { border-top: 1px solid var(--pg-borda); padding-top: .9rem; }
.pg-passo b { font-family: var(--pg-cond); font-size: 2.6rem; color: var(--pg-amarelo); line-height: 1; display: block; }
.pg-passo strong { font-family: var(--pg-cond); font-size: 1.3rem; text-transform: uppercase; display: block; margin: .3rem 0; }
.pg-passo span { color: var(--pg-suave); }
.pg-aviso { color: var(--pg-suave); font-size: .82rem; letter-spacing: .04em; }
.pg-aviso b { color: #0B0B0C; background: var(--pg-suave); padding: .05rem .35rem; margin-right: .4rem; font-size: .7rem; letter-spacing: .1em; }

@media (max-width: 640px) {
  .pg-comp-linha { grid-template-columns: 3rem 1fr 6.5rem 1fr 3rem; gap: .4rem; }
  .pg-probs { grid-template-columns: 1fr; }
  .pg-prob + .pg-prob { border-left: 0; border-top-width: 6px; }
  .pg-sigla { width: 2.6rem; height: 2.6rem; font-size: .95rem; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""


# Básico -----------------------------------------------------------------

def aplicar_estilo() -> None:
    st.html(_CSS)


def html(conteudo: str) -> None:
    st.markdown(conteudo, unsafe_allow_html=True)


def secao(titulo: str, legenda: str = "") -> None:
    extra = f'<span class="pg-secao-leg">{escape(legenda)}</span>' if legenda else ""
    html(f'<div class="pg-secao"><h3>{escape(titulo)}</h3>{extra}</div>')


def aviso_dados_falsos() -> None:
    if dados.USANDO_DADOS_FALSOS:
        html('<p class="pg-aviso"><b>DEMO</b>Dados de demonstração: as telas ainda não estão ligadas ao modelo.</p>')


def formatar_pct(valor):

    if pd.isna(valor):
        return "N/D"

    return f"{float(valor) * 100:.1f}%".replace(".", ",")


def formatar_num(valor):

    if pd.isna(valor):
        return "N/D"

    numero = float(valor)

    if numero.is_integer():
        return str(int(numero))

    return f"{numero:.1f}".replace(".", ",")


def formatar_hora(valor):

    if pd.isna(valor):
        return "A definir"

    if hasattr(valor, "strftime"):
        return valor.strftime("%H:%M")

    return str(valor)


def sigla(nome: str) -> str:
    """Sigla de 3 letras no estilo de placar (FLA, MCI, RMA)."""
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFD", nome) if unicodedata.category(c) != "Mn"
    )
    partes = [p for p in sem_acento.replace("-", " ").split() if p.lower() not in {"de", "do", "da"}]
    if len(partes) == 1:
        return partes[0][:3].upper()
    return (partes[0][0] + partes[-1][:2]).upper()

PASTA_ESCUDOS = (
    Path(__file__).resolve().parent
    / "assets"
    / "escudos"
)


def nome_arquivo_escudo(nome):
    nome = unicodedata.normalize("NFKD", nome)

    nome = "".join(
        c for c in nome
        if not unicodedata.combining(c)
    )

    nome = nome.lower().strip()
    nome = nome.replace("&", "and")
    nome = nome.replace(" ", "_")

    return f"{nome}.png"


@lru_cache(maxsize=128)
def carregar_escudo(nome):
    caminho = PASTA_ESCUDOS / nome_arquivo_escudo(nome)

    if not caminho.is_file():
        return None

    imagem = base64.b64encode(
        caminho.read_bytes()
    ).decode("ascii")

    return f"data:image/png;base64,{imagem}"


def escudo_html(nome, tamanho=40, mandante=True):
    imagem = carregar_escudo(nome)

    if imagem:
        return (
            f'<img src="{imagem}" '
            f'alt="{escape(nome)}" '
            f'title="{escape(nome)}" '
            f'style="width:{tamanho}px;'
            f'height:{tamanho}px;'
            f'object-fit:contain;'
            f'flex-shrink:0;'
            f'vertical-align:middle;">'
        )

    fundo = "#FACC15" if mandante else "#F4F4F5"

    return (
        f'<span class="pg-sigla" '
        f'style="width:{tamanho}px;'
        f'height:{tamanho}px;'
        f'background:{fundo};'
        f'color:#0B0B0C;">'
        f'{sigla(nome)}</span>'
    )


def rotulo_dia(dia) -> str:
    return f"{_DIAS_SEMANA[dia.weekday()]} {dia:%d/%m}"


# Partida ----------------------------------------------------------------


def placar_partida(partida: dict) -> None:

    m = partida["mandante"]
    v = partida["visitante"]

    gm = partida.get("gols_mandante")
    gv = partida.get("gols_visitante")

    finalizado = (
        partida.get("status") == "finished"
        and pd.notna(gm)
        and pd.notna(gv)
    )

    if finalizado:
        centro = (
            f'<div>{int(gm)} - {int(gv)}</div>'
            '<div style="font-size:12px;'
            'font-weight:500;color:#9ca3af;'
            'margin-top:6px;">Finalizado</div>'
        )
    else:
        hora = formatar_hora(partida.get("hora"))
        centro = escape(hora)

    estadio = partida.get("estadio")

    if pd.isna(estadio) or not estadio:
        estadio = ""

    html(
        f'<div class="pg-placar">'
        f'<div class="pg-placar-topo">'
        f'<span>{escape(partida["campeonato"])}</span>'
        f'<span>{rotulo_dia(partida["data"])}</span>'
        f'</div>'
        f'<div class="pg-placar-linha">'
        f'<div class="pg-time casa">'
        f'{escudo_html(m, 72, True)}'
        f'<span class="pg-nome">{escape(m)}</span>'
        f'</div>'
        f'<div class="pg-hora">{centro}</div>'
        f'<div class="pg-time fora">'
        f'<span class="pg-nome">{escape(v)}</span>'
        f'{escudo_html(v, 72, False)}'
        f'</div>'
        f'</div>'
        f'<div class="pg-placar-rodape">'
        f'{escape(str(estadio))}'
        f'</div>'
        f'</div>'
    )


def forma_html(resultados: list[str]) -> str:
    """Quadrados V/E/D, da partida mais recente para a mais antiga."""
    itens = "".join(
        f'<span style="background:{_CORES_FORMA.get(r, "#3F3F46")}" title="{_NOMES_FORMA.get(r, r)}">{escape(r)}</span>'
        for r in resultados
    )
    return f'<div class="pg-forma" aria-label="{escape(", ".join(_NOMES_FORMA.get(r, r) for r in resultados))}">{itens}</div>'


def comparacao(mandante, visitante, linhas):

    partes = [
        f'<div class="pg-comp-cab">'
        f'<span style="color:{COR_MANDANTE}">'
        f'{escape(mandante)}</span>'
        f'<span>{escape(visitante)}</span>'
        f'</div><div class="pg-comp">'
    ]

    for rotulo, vm, vv, maior_melhor in linhas:

        if pd.isna(vm) or pd.isna(vv):

            pm = 0
            pv = 0

            melhor_m = False
            melhor_v = False

        else:

            vm = float(vm)
            vv = float(vv)

            total = (vm + vv) or 1

            pm = vm / total * 100
            pv = vv / total * 100

            melhor_m = (
                vm > vv
                if maior_melhor
                else vm < vv
            )

            melhor_v = (
                vv > vm
                if maior_melhor
                else vv < vm
            )

        partes.append(f"""
<div class="pg-comp-linha">

  <span class="pg-comp-valor casa"
        style="color:{COR_MANDANTE if melhor_m else TEXTO_SUAVE}">
    {formatar_num(vm)}
  </span>

  <div class="pg-comp-barra casa">
    <i style="width:{pm:.0f}%;background:{COR_MANDANTE}"></i>
  </div>

  <span class="pg-comp-rotulo">
    {escape(rotulo)}
  </span>

  <div class="pg-comp-barra">
    <i style="width:{pv:.0f}%;background:{COR_VISITANTE}"></i>
  </div>

  <span class="pg-comp-valor"
        style="color:{COR_VISITANTE if melhor_v else TEXTO_SUAVE}">
    {formatar_num(vv)}
  </span>

</div>
""")

    partes.append("</div>")

    html("".join(partes))


def selecionar_partida() -> dict | None:
    """Devolve a partida escolhida na tela de partidas, ou orienta a escolher uma."""
    partida_id = st.session_state.get(CHAVE_PARTIDA)
    if partida_id is not None:
        try:
            return dados.obter_partida(partida_id)
        except KeyError:
            st.session_state.pop(CHAVE_PARTIDA, None)
            st.warning("A partida escolhida não está mais disponível. Escolha outra.")
    else:
        st.info("Nenhuma partida escolhida. Escolha um jogo na tela de partidas para ver a análise.")
    st.page_link("paginas/partidas.py", label="Escolher partida", icon=":material/arrow_forward:")
    return None


# Gráficos ---------------------------------------------------------------

def tema_grafico(grafico: alt.Chart) -> alt.Chart:
    return (
        grafico.configure(font="Barlow", background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=TEXTO_SUAVE, titleColor=TEXTO_SUAVE, gridColor=BORDA,
            domainColor=BORDA, tickColor=BORDA, labelFontSize=13, titleFontSize=12,
            titleFontWeight=600, labelLimit=320,
        )
        .configure_legend(labelColor=TEXTO, labelFontSize=13, symbolType="square", labelLimit=0)
    )


_CSS_V2 = """
<style>

:root {
    --pg-cond: Arial, sans-serif;
    --pg-amarelo: #FACC15;
    --pg-borda: #2B303A;
    --pg-sup: #1B1E25;
    --pg-suave: #9CA3AF;
    --pg-texto: #F1F3F5;
}

.stApp {
    background: #101216;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    font-family: Arial, sans-serif !important;
    text-transform: none !important;
    letter-spacing: normal !important;
}

h1 {
    font-size: 1.7rem !important;
}

[data-testid="stHeader"] {
    background: #171A20;
}

[data-testid="stSidebar"] {
    background: #171A20;
    border-right: 1px solid #2B303A;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

.stButton button {
    border-radius: 9px;
    font-size: .85rem;
}

.pg-secao {
    margin: 1.5rem 0 .8rem;
}

.pg-secao h3,
.stMarkdown .pg-secao h3 {
    font-family: Arial, sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    border-left: 3px solid #FACC15;
}

.pg-placar {
    border-radius: 16px;
    overflow: hidden;
    background: #1B1E25;
}

.pg-placar-topo {
    background: #222630;
    color: #FACC15;
    font-size: .8rem;
    text-transform: none;
    letter-spacing: normal;
}

.pg-placar-linha {
    padding: 1.5rem 1rem;
}

.pg-time,
.pg-time.fora {
    flex-direction: column;
    text-align: center;
    justify-content: center;
}

.pg-time.fora img,
.pg-time.fora .pg-sigla {
    order: -1;
}

.pg-nome {
    font-family: Arial, sans-serif;
    font-size: 1rem;
    font-weight: 600;
    text-transform: none;
}

.pg-hora {
    font-size: 1.8rem;
    border: none;
}

.pg-forma span {
    border-radius: 7px;
    font-size: .8rem;
}

.pg-comp-valor {
    font-size: 1rem;
}

.pg-comp-rotulo {
    text-transform: none;
    letter-spacing: normal;
}

.pg-comp-barra {
    height: 6px;
    border-radius: 8px;
    overflow: hidden;
}

.pg-probs {
    border-radius: 12px;
    overflow: hidden;
    background: #1B1E25;
}

.pg-prob-valor {
    font-size: 2.2rem;
}

.pg-destaque {
    border-radius: 8px;
    font-size: .9rem;
}

.pg-barra-prob {
    height: 7px;
    border-radius: 8px;
    overflow: hidden;
}

.pg-v2-time {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 3px 0;
    font-size: .9rem;
    font-weight: 500;
    color: #F1F3F5;
}

.pg-v2-hora {
    text-align: center;
    color: #9CA3AF;
    font-size: .85rem;
    font-weight: 600;
}

.pg-v2-liga {
    font-size: .95rem;
    font-weight: 700;
    color: #FACC15;
    padding: 10px 0;
}

.pg-sigla {
    border-radius: 6px;
    font-size: .65rem;
}

</style>
"""


def aplicar_estilo():
    st.html(_CSS)
    st.html(_CSS_V2)


_CSS_NAVEGACAO = """
<style>

.block-container {
    padding-top: 4.5rem !important;
}

.pg-match-row {
    display: grid;
    grid-template-columns: 65px 1fr 24px;
    align-items: center;
    gap: 14px;
    padding: 9px 12px;
    min-height: 76px;
    border-bottom: 1px solid #2B303A;
}

.pg-match-hour {
    color: #9CA3AF;
    font-size: .85rem;
    text-align: center;
    border-right: 1px solid #30343D;
}

.pg-match-arrow {
    color: #9CA3AF;
    font-size: 1.6rem;
    text-align: center;
}

.pg-match-teams {
    min-width: 0;
}

.pg-v2-time {
    font-size: .88rem;
    padding: 2px 0;
}

div[class*="st-key-pg_match_"] {
    position: relative;
    border-radius: 8px;
    transition: background .15s;
}

div[class*="st-key-pg_match_"]:hover {
    background: #252A33;
}

div[class*="st-key-pg_match_"]
[data-testid="stButton"] {
    position: absolute;
    inset: 0;
    z-index: 10;
}

div[class*="st-key-pg_match_"]
[data-testid="stButton"] button {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    opacity: 0;
    cursor: pointer;
}

div[class*="st-key-pg_match_"]:focus-within {
    outline: 2px solid #FACC15;
}

.pg-v2-liga {
    padding: 4px 0;
}

[data-testid="stSegmentedControl"] button {
    border-radius: 8px;
    font-size: .85rem;
}

.pg-placar {
    margin-bottom: .3rem;
}

.pg-placar-linha {
    padding: 1rem;
}

.pg-secao {
    margin-top: 1.2rem;
}

.pg-rotulo {
    letter-spacing: normal;
}

</style>
"""


def aplicar_estilo():
    st.html(_CSS)
    st.html(_CSS_V2)
    st.html(_CSS_NAVEGACAO)


_CSS_H2H = """
<style>

.pg-h2h-titulo {
    text-align: center;
    color: #9CA3AF;
    font-size: .85rem;
    margin-bottom: 16px;
}

.pg-h2h-resumo {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    align-items: end;
    margin-bottom: 20px;
}

.pg-h2h-resumo > div {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
}

.pg-h2h-resumo strong {
    font-size: 30px;
}

.pg-h2h-resumo small {
    color: #9CA3AF;
    font-size: 12px;
}

.pg-h2h-jogo {
    padding: 14px 0;
    border-bottom: 1px solid #30343D;
}

.pg-h2h-jogo:last-child {
    border-bottom: none;
}

.pg-h2h-data {
    text-align: center;
    font-size: 11px;
    color: #9CA3AF;
    margin-bottom: 8px;
}

.pg-h2h-linha {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 75px minmax(0, 1fr);
    align-items: center;
    gap: 12px;
}

.pg-h2h-casa,
.pg-h2h-fora {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    font-weight: 600;
}

.pg-h2h-casa {
    justify-content: flex-end;
    text-align: right;
}

.pg-h2h-fora {
    justify-content: flex-start;
}

.pg-h2h-placar {
    background: #30343D;
    border-radius: 8px;
    padding: 8px;
    text-align: center;
    font-size: 17px;
    font-weight: 700;
}

.pg-h2h-linha .perdedor {
    color: #9CA3AF;
    font-weight: 400;
}

</style>
"""


def aplicar_estilo():
    st.html(_CSS)
    st.html(_CSS_V2)
    st.html(_CSS_NAVEGACAO)
    st.html(_CSS_H2H)


_CSS_CORRECAO_CLIQUE = """
<style>

div[class*="st-key-pg_match_"] {
    position: relative !important;
    isolation: isolate;
    overflow: visible !important;
    cursor: pointer;
    height: auto !important;
    min-height: 88px;
    border-radius: 8px;
    box-sizing: border-box;
}

div[class*="st-key-pg_match_"]
[data-testid="stVerticalBlock"] {
    position: static !important;
    gap: 0 !important;
    height: auto !important;
    overflow: visible !important;
}

div[class*="st-key-pg_match_"]
[data-testid="stElementContainer"]:has(
    [data-testid="stButton"]
) {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 20 !important;
}

div[class*="st-key-pg_match_"]
[data-testid="stButton"] {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
}

div[class*="st-key-pg_match_"]
[data-testid="stButton"] button {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    opacity: 0 !important;
    cursor: pointer !important;
}

.pg-match-row {
    display: grid;
    grid-template-columns: 65px minmax(0, 1fr) 24px;
    align-items: center;
    gap: 14px;
    min-height: 88px;
    height: auto !important;
    padding: 12px 14px;
    box-sizing: border-box;
    overflow: visible !important;
    pointer-events: none;
}

.pg-match-teams {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 4px;
    min-width: 0;
    height: auto !important;
    overflow: visible !important;
}

.pg-match-row .pg-v2-time {
    display: flex;
    align-items: center;
    gap: 10px;
    min-height: 28px;
    height: auto !important;
    line-height: 1.4;
    padding: 2px 0;
    white-space: normal;
    overflow-wrap: anywhere;
    overflow: visible !important;
}

.pg-match-row .pg-v2-time img {
    width: 24px;
    height: 24px;
    object-fit: contain;
    flex-shrink: 0;
}

.pg-match-hour {
    align-self: center;
    line-height: 1.4;
}

.pg-match-arrow {
    align-self: center;
    line-height: 1;
}

div[class*="st-key-pg_match_"]:hover {
    background: #252A33;
}

div[class*="st-key-pg_match_"]:focus-within {
    outline: 2px solid #FACC15;
}

@media (max-width: 640px) {

    .pg-match-row {
        grid-template-columns: 48px minmax(0, 1fr) 16px;
        gap: 8px;
        padding: 12px 8px;
    }

    .pg-match-row .pg-v2-time {
        font-size: .82rem;
    }

}

</style>
"""


def aplicar_estilo():
    st.html(_CSS)
    st.html(_CSS_V2)
    st.html(_CSS_NAVEGACAO)
    st.html(_CSS_H2H)
    st.html(_CSS_CORRECAO_CLIQUE)
    st.html(_CSS_ALINHAMENTO_PROB)



_CSS_MOBILE = """
<style>

@media (max-width: 640px) {

    .block-container {
        padding-left: 12px !important;
        padding-right: 12px !important;
        padding-top: 3.8rem !important;
    }

    /* Cartões de probabilidades */

    .pg-probs {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }

    .pg-prob {
        padding: 12px 6px;
        min-width: 0;
        text-align: center;
        border-top-width: 4px !important;
    }

    .pg-prob + .pg-prob {
        border-left: 1px solid #30343D;
    }

    .pg-prob-valor {
        font-size: clamp(1.1rem, 5vw, 1.7rem);
        margin-top: 8px;
    }

    .pg-prob .pg-rotulo {
        font-size: .62rem;
        line-height: 1.4;
        overflow-wrap: anywhere;
    }

    .pg-prob .pg-tag {
        display: block;
        width: fit-content;
        margin: 5px auto;
        padding: 3px;
        font-size: .48rem;
        letter-spacing: 0;
    }

    /* Cabeçalho da partida */

    .pg-placar-linha {
        padding: 14px 8px;
        gap: 6px;
    }

    .pg-time img {
        width: 54px !important;
        height: 54px !important;
    }

    .pg-nome {
        font-size: .85rem;
    }

    .pg-hora {
        font-size: 1.5rem;
        padding: 4px;
    }

    .pg-placar-rodape {
        font-size: .75rem;
    }

    /* Comparação de estatísticas */

    .pg-comp-linha {
        grid-template-columns:
            30px 1fr minmax(80px, 100px) 1fr 30px;
        gap: 6px;
        padding: 12px 0;
    }

    .pg-comp-rotulo {
        font-size: .72rem;
    }

    .pg-comp-valor {
        font-size: .9rem;
    }

    .pg-comp-cab {
        font-size: .85rem;
    }

    /* Listagem das partidas */

    .pg-match-row {
        min-height: 76px;
        padding: 8px 4px;
        gap: 6px;
    }

    div[class*="st-key-pg_match_"] {
        min-height: 76px;
    }

    .pg-match-row .pg-v2-time {
        font-size: .82rem;
        gap: 7px;
    }

    /* Espaçamento geral */

    .pg-secao {
        margin: 1rem 0 .6rem;
    }

    .pg-secao h3 {
        font-size: 1.05rem !important;
    }

    [data-testid="stAlert"] {
        font-size: .78rem;
    }

}

</style>
"""


def aplicar_estilo():
    st.html(_CSS)
    st.html(_CSS_V2)
    st.html(_CSS_NAVEGACAO)
    st.html(_CSS_H2H)
    st.html(_CSS_CORRECAO_CLIQUE)
    st.html(_CSS_MOBILE)




_CSS_ALINHAMENTO_PROB = """
<style>

.pg-prob {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
}

.pg-prob .pg-rotulo {
    min-height: 3em;
    display: flex;
    align-items: center;
    justify-content: center;
}

.pg-prob-valor {
    margin-top: 6px;
}

.pg-prob .pg-tag {
    margin-top: 8px;
}

</style>
"""
