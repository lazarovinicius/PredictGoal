from html import escape

import altair as alt
import pandas as pd
import streamlit as st

import dados
from componentes import (
    COR_CONTRA,
    COR_EMPATE,
    COR_MANDANTE,
    COR_VISITANTE,
    aviso_dados_falsos,
    formatar_pct,
    html,
    placar_partida,
    secao,
    selecionar_partida,
    tema_grafico,
)

st.title("Probabilidades")
aviso_dados_falsos()

partida = selecionar_partida()
if partida is None:
    st.stop()

placar_partida(partida)
probs = dados.probabilidades(partida["partida_id"])
mandante, visitante = partida["mandante"], partida["visitante"]

resultados = [
    (f"Vitória {mandante}", probs["vitoria_mandante"], COR_MANDANTE),
    ("Empate", probs["empate"], COR_EMPATE),
    (f"Vitória {visitante}", probs["vitoria_visitante"], COR_VISITANTE),
]
descricoes = {
    f"Vitória {mandante}": f"vitória do <b>{escape(mandante)}</b>",
    "Empate": "<b>empate</b>",
    f"Vitória {visitante}": f"vitória do <b>{escape(visitante)}</b>",
}
favorito, prob_fav, _ = max(resultados, key=lambda r: r[1])

# ----------------------------------------------------------------------
secao("Resultado previsto")
blocos = "".join(
    f'<div class="pg-prob" style="border-top-color:{cor}">'
    f'<div class="pg-rotulo">{escape(rotulo)}{"<span class=pg-tag>MAIS PROVÁVEL</span>" if rotulo == favorito else ""}</div>'
    f'<div class="pg-prob-valor">{formatar_pct(valor)}</div></div>'
    for rotulo, valor, cor in resultados
)
barra = "".join(
    f'<i style="width:{valor * 100:.2f}%;background:{cor}" title="{escape(rotulo)}: {formatar_pct(valor)}"></i>'
    for rotulo, valor, cor in resultados
)
html(f'<div class="pg-probs">{blocos}</div><div class="pg-barra-prob">{barra}</div>')

if prob_fav < 0.40:
    frase = f"Jogo equilibrado: nenhum resultado passa de 40%. O mais provável é {descricoes[favorito]}."
else:
    frase = f"O resultado mais provável é {descricoes[favorito]}, com {formatar_pct(prob_fav)}."
html(f'<div class="pg-destaque">{frase}</div>')

# ----------------------------------------------------------------------
shap = dados.explicacao_shap(partida["partida_id"])
contrib = shap["contribuicoes"].copy()
a_favor_rotulo = f"Aumenta a chance do {mandante}"
contra_rotulo = f"Diminui a chance do {mandante}"
contrib["efeito"] = contrib["valor_shap"].map(lambda v: a_favor_rotulo if v > 0 else contra_rotulo)

secao(
    "Por que o modelo prevê isso",
    f"Impacto de cada fator na chance de vitória do {mandante} · média do modelo: {formatar_pct(shap['valor_base'])}",
)
grafico_shap = (
    alt.Chart(contrib)
    .mark_bar(height=18)
    .encode(
        y=alt.Y("feature:N", title=None, sort=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=10)),
        x=alt.X("valor_shap:Q", title="Impacto na probabilidade (SHAP)", axis=alt.Axis(format="+.0%", tickCount=6)),
        color=alt.Color(
            "efeito:N",
            scale=alt.Scale(domain=[a_favor_rotulo, contra_rotulo], range=[COR_MANDANTE, COR_CONTRA]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Fator"),
            alt.Tooltip("valor_feature:Q", title="Valor"),
            alt.Tooltip("valor_shap:Q", title="Impacto", format="+.1%"),
        ],
    )
    .properties(height=36 * len(contrib))
)
regra_zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#71717A").encode(x="zero:Q")
st.altair_chart(tema_grafico(grafico_shap + regra_zero), width="stretch")

# ----------------------------------------------------------------------
a_favor = contrib[contrib["valor_shap"] > 0].head(3)["feature"].str.lower().tolist()
contra = contrib[contrib["valor_shap"] < 0].head(3)["feature"].str.lower().tolist()


def _lista(itens: list[str]) -> str:
    return itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + " e " + itens[-1]


secao("Análise inteligente")
with st.container(border=True):
    st.markdown(
        f"O modelo dá **{formatar_pct(probs['vitoria_mandante'])}** de chance de vitória ao "
        f"**{mandante}**, **{formatar_pct(probs['empate'])}** de empate e "
        f"**{formatar_pct(probs['vitoria_visitante'])}** de vitória ao **{visitante}**."
    )
    if a_favor:
        st.markdown(f":material/trending_up: **A favor do {mandante}:** {_lista(a_favor)}.")
    if contra:
        st.markdown(f":material/trending_down: **Contra o {mandante}:** {_lista(contra)}.")

# ----------------------------------------------------------------------
with st.expander("Desempenho do modelo"):
    m = dados.metricas_modelo()
    k1, k2, k3 = st.columns(3)
    k1.metric("Acurácia", formatar_pct(m["acuracia"]), help="Acertos do resultado em partidas de teste.")
    k2.metric("Log loss", f"{m['log_loss']:.3f}".replace(".", ","), help="Quanto menor, melhor.")
    k3.metric("Brier score", f"{m['brier_score']:.3f}".replace(".", ","), help="Quanto menor, melhor.")
    st.caption(
        f"{m['modelo']} treinado com {m['partidas_treino']} partidas e testado com "
        f"{m['partidas_teste']}. Atualizado em {m['atualizado_em']:%d/%m/%Y %H:%M}."
    )

st.caption("As previsões são estimativas probabilísticas e não garantem resultados futuros.")
