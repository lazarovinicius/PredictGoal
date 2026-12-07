from datetime import date, timedelta
from html import escape

import streamlit as st

import dados
from componentes import (
    CHAVE_PARTIDA,
    aviso_dados_falsos,
    formatar_pct,
    html,
    rotulo_dia,
    secao,
    sigla,
)

html("""
<div class="pg-hero">
  <h1>Preveja o jogo.<br><em>Entenda o porquê.</em></h1>
  <p>Probabilidades de vitória, empate e derrota calculadas por Machine Learning,
  com os fatores que pesaram em cada previsão.</p>
</div>""")

c_cta, c_aviso = st.columns([1, 3], vertical_alignment="center")
if c_cta.button("Ver partidas", type="primary", icon=":material/arrow_forward:", width="stretch"):
    st.switch_page("paginas/partidas.py")
with c_aviso:
    aviso_dados_falsos()

# ----------------------------------------------------------------------
hoje = date.today()
proximas = dados.listar_partidas(hoje, hoje + timedelta(days=14)).head(4)

if not proximas.empty:
    secao("Próximos jogos")
    for coluna, (_, jogo) in zip(st.columns(4), proximas.iterrows()):
        with coluna.container(border=True):
            html(
                f'<div class="pg-liga">{escape(jogo["campeonato"])}</div>'
                f'<div class="pg-liga" style="color:#F4F4F5">{rotulo_dia(jogo["data"])} · {jogo["hora"]:%H:%M}</div>'
                f'<div class="pg-jogo" style="margin:.5rem 0 .2rem">'
                f'<span class="pg-mini" style="background:#FACC15">{sigla(jogo["mandante"])}</span>'
                f'<span class="x">×</span>'
                f'<span class="pg-mini" style="background:#F4F4F5">{sigla(jogo["visitante"])}</span></div>'
                f'<div style="color:#A1A1AA;font-size:.9rem">{escape(jogo["mandante"])} × {escape(jogo["visitante"])}</div>'
            )
            if st.button("Analisar", key=f"inicio-{jogo['partida_id']}", width="stretch"):
                st.session_state[CHAVE_PARTIDA] = jogo["partida_id"]
                st.switch_page("paginas/estatisticas.py")

# ----------------------------------------------------------------------
secao("Como funciona")
passos = [
    ("Escolha a partida", "Filtre por data e campeonato e selecione o jogo."),
    ("Compare os times", "Forma recente, confrontos diretos, casa e fora, ataque e defesa."),
    ("Entenda a previsão", "Probabilidades do modelo e os fatores que mais pesaram."),
]
for coluna, (i, (titulo, texto)) in zip(st.columns(3, gap="large"), enumerate(passos, 1)):
    with coluna:
        html(f'<div class="pg-passo"><b>{i:02d}</b><strong>{titulo}</strong><span>{texto}</span></div>')

# ----------------------------------------------------------------------
m = dados.metricas_modelo()
secao("O modelo", f"{m['modelo']} · atualizado em {m['atualizado_em']:%d/%m/%Y}")
k1, k2, k3 = st.columns(3)
k1.metric("Acurácia nos testes", formatar_pct(m["acuracia"]))
k2.metric("Partidas usadas no treino", f"{m['partidas_treino']:,}".replace(",", "."))
k3.metric("Campeonatos", len(dados.listar_campeonatos()))

st.divider()
st.caption(
    "As previsões são estimativas probabilísticas produzidas por modelos de "
    "Machine Learning e não garantem resultados futuros."
)
