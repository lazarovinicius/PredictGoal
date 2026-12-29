from html import escape

import pandas as pd
import streamlit as st

import dados
from componentes import (
    COR_MANDANTE,
    COR_VISITANTE,
    aviso_dados_falsos,
    comparacao,
    forma_html,
    formatar_pct,
    html,
    placar_partida,
    secao,
    selecionar_partida,
)

st.title("Estatísticas")
aviso_dados_falsos()

partida = selecionar_partida()
if partida is None:
    st.stop()

placar_partida(partida)
stats = dados.estatisticas_partida(partida["partida_id"])
mandante, visitante = stats["mandante"], stats["visitante"]

# ----------------------------------------------------------------------
secao("Forma recente", "Da partida mais recente (à esquerda) para a mais antiga")
for coluna, time_, cor in zip(st.columns(2, gap="large"), (mandante, visitante), (COR_MANDANTE, COR_VISITANTE)):
    with coluna.container(border=True):
        pontos = sum({"V": 3, "E": 1}.get(r, 0) for r in time_["ultimos_5"])
        html(
            f'<div style="display:flex;justify-content:space-between;align-items:baseline">'
            f'<span class="pg-jogo" style="color:{cor}">{escape(time_["nome"])}</span>'
            f'<span class="pg-rotulo">{pontos} de 15 pontos nos últimos 5</span></div>'
        )
        html('<div class="pg-rotulo" style="margin:.8rem 0 .35rem">Últimos 5</div>' + forma_html(time_["ultimos_5"]))
        html('<div class="pg-rotulo" style="margin:.8rem 0 .35rem">Últimos 10</div>' + forma_html(time_["ultimos_10"]))

# ----------------------------------------------------------------------
secao("Ataque e defesa", "Médias por jogo nos últimos 10 jogos · em cinza, o time em desvantagem")
comparacao(
    mandante["nome"],
    visitante["nome"],
    [
        ("Gols marcados", mandante["gols_marcados_media"], visitante["gols_marcados_media"], True),
        ("Gols sofridos", mandante["gols_sofridos_media"], visitante["gols_sofridos_media"], False),
        ("Finalizações", mandante["finalizacoes_media"], visitante["finalizacoes_media"], True),
        ("Finalizações no alvo", mandante["finalizacoes_no_alvo_media"], visitante["finalizacoes_no_alvo_media"], True),
        ("Posse de bola (%)", mandante["posse_media"], visitante["posse_media"], True),
        ("Escanteios", mandante["escanteios_media"], visitante["escanteios_media"], True),
        ("Jogos sem sofrer gol", mandante["jogos_sem_sofrer_gol"], visitante["jogos_sem_sofrer_gol"], True),
    ],
)

# ----------------------------------------------------------------------
secao("Casa e fora", "Mandante jogando em casa, visitante jogando fora")
locais = [
    (mandante["nome"], "em casa", mandante["como_mandante"], COR_MANDANTE),
    (visitante["nome"], "fora de casa", visitante["como_visitante"], COR_VISITANTE),
]
for coluna, (nome, onde, d, cor) in zip(st.columns(2, gap="large"), locais):
    with coluna.container(border=True):
        html(
            f'<span class="pg-jogo" style="color:{cor}">{escape(nome)}</span> '
            f'<span class="pg-rotulo">{onde} · últimos {d["jogos"]} jogos</span>'
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Vitórias", d["vitorias"])
        m2.metric("Empates", d["empates"])
        m3.metric("Derrotas", d["derrotas"])
        m4.metric("Aproveit.", formatar_pct(d["aproveitamento"]))
        st.caption(f"{d['gols_marcados']} gols marcados e {d['gols_sofridos']} sofridos")

# ----------------------------------------------------------------------
confrontos = stats["confrontos_diretos"].copy()


def _vencedor(linha: pd.Series) -> str:
    if linha["gols_mandante"] > linha["gols_visitante"]:
        return linha["mandante"]
    if linha["gols_mandante"] < linha["gols_visitante"]:
        return linha["visitante"]
    return "Empate"


if confrontos.empty:

    confrontos["vencedor"] = pd.Series(
        dtype=str
    )

else:

    confrontos["vencedor"] = confrontos.apply(
        _vencedor,
        axis=1,
    )
contagem = confrontos["vencedor"].value_counts()
vm = int(contagem.get(mandante["nome"], 0))
ve = int(contagem.get("Empate", 0))
vv = int(contagem.get(visitante["nome"], 0))

secao("Confrontos diretos", f"Últimos {len(confrontos)} jogos entre os dois")
r1, r2, r3 = st.columns(3)
r1.metric(f"Vitórias {mandante['nome']}", vm)
r2.metric("Empates", ve)
r3.metric(f"Vitórias {visitante['nome']}", vv)
total = max(vm + ve + vv, 1)
html(
    '<div class="pg-barra-prob" style="margin:0 0 1rem">'
    f'<i style="width:{vm / total * 100:.1f}%;background:{COR_MANDANTE}"></i>'
    f'<i style="width:{ve / total * 100:.1f}%;background:#52525B"></i>'
    f'<i style="width:{vv / total * 100:.1f}%;background:{COR_VISITANTE}"></i></div>'
)

confrontos["Placar"] = (
    confrontos["mandante"] + "  " + confrontos["gols_mandante"].astype(str)
    + " × " + confrontos["gols_visitante"].astype(str) + "  " + confrontos["visitante"]
)
st.dataframe(
    confrontos[["data", "campeonato", "Placar"]].rename(columns={"data": "Data", "campeonato": "Campeonato"}),
    hide_index=True,
    width="stretch",
    column_config={"Data": st.column_config.DateColumn(format="DD/MM/YYYY")},
)

st.write("")
if st.button("Ver probabilidades", type="primary", icon=":material/arrow_forward:"):
    st.switch_page("paginas/probabilidades.py")
