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


def exibir_probabilidades_partida(partida):
    partida_id = partida["partida_id"]

    mandante = partida["mandante"]
    visitante = partida["visitante"]


    with st.spinner("Calculando previsões dos modelos..."):

        modelos = dados.comparar_modelos(
            partida_id
        )


    probs_rf = modelos[
        "random_forest"
    ]["probabilidades"]

    probs_dc = modelos[
        "dixon_coles"
    ]["probabilidades"]


    def exibir_probabilidades(probs):

        resultados = [
            (
                f"Vitória {mandante}",
                probs["vitoria_mandante"],
                COR_MANDANTE,
            ),
            (
                "Empate",
                probs["empate"],
                COR_EMPATE,
            ),
            (
                f"Vitória {visitante}",
                probs["vitoria_visitante"],
                COR_VISITANTE,
            ),
        ]

        maior_probabilidade = max(
            item[1] for item in resultados
        )

        favoritos = [
            item[0]
            for item in resultados
            if abs(
                item[1] - maior_probabilidade
            ) < 1e-10
        ]

        blocos = ""

        for rotulo, valor, cor in resultados:

            destaque = (
                '<span class="pg-tag">MAIS PROVÁVEL</span>'
                if rotulo in favoritos
                else ""
            )

            blocos += (
                f'<div class="pg-prob" '
                f'style="border-top-color:{cor}">'
                f'<div class="pg-rotulo">'
                f'{escape(rotulo)}{destaque}</div>'
                f'<div class="pg-prob-valor">'
                f'{formatar_pct(valor)}</div></div>'
            )

        barra = "".join(
            f'<i style="width:{valor * 100:.2f}%;'
            f'background:{cor}"></i>'
            for _, valor, cor in resultados
        )

        html(
            f'<div class="pg-probs">{blocos}</div>'
            f'<div class="pg-barra-prob">{barra}</div>'
        )

        if len(favoritos) == 1:

            html(
                f'<div class="pg-destaque">'
                f'Resultado mais provável: '
                f'<b>{escape(favoritos[0])}</b>, '
                f'com {formatar_pct(maior_probabilidade)}.'
                f'</div>'
            )

        else:

            st.info(
                "Existem resultados com a mesma "
                "probabilidade máxima."
            )


    secao(
        "Previsões dos modelos",
        "Machine Learning e modelagem estatística",
    )

    tab_rf, tab_dc, tab_comparacao = st.tabs([
        "Random Forest",
        "Dixon-Coles",
        "Comparação",
    ])


    with tab_rf:

        exibir_probabilidades(probs_rf)

        st.caption(
            "Modelo operacional Random Forest V1.0.0."
        )


    with tab_dc:

        exibir_probabilidades(probs_dc)

        st.caption(
            "Modelo estatístico Dixon-Coles V2.0.1. "
            "Considera força ofensiva, defensiva, "
            "mando de campo e histórico de resultados."
        )


    with tab_comparacao:

        tabela = pd.DataFrame({
            "Resultado": [
                f"Vitória {mandante}",
                "Empate",
                f"Vitória {visitante}",
            ],
            "Random Forest": [
                formatar_pct(
                    probs_rf["vitoria_mandante"]
                ),
                formatar_pct(
                    probs_rf["empate"]
                ),
                formatar_pct(
                    probs_rf["vitoria_visitante"]
                ),
            ],
            "Dixon-Coles": [
                formatar_pct(
                    probs_dc["vitoria_mandante"]
                ),
                formatar_pct(
                    probs_dc["empate"]
                ),
                formatar_pct(
                    probs_dc["vitoria_visitante"]
                ),
            ],
        })

        st.dataframe(
            tabela,
            hide_index=True,
            width="stretch",
        )


    secao(
        "Por que o Random Forest prevê isso?",
        "Explicabilidade com SHAP",
    )


    with st.spinner("Analisando os fatores da previsão..."):

        shap = dados.explicacao_shap(
            partida_id
        )


    contrib = shap[
        "contribuicoes"
    ].copy()


    classes = {
        "home_win": f"vitória do {mandante}",
        "away_win": f"vitória do {visitante}",
        "draw": "empate",
        "vitoria_mandante": f"vitória do {mandante}",
        "vitoria_visitante": f"vitória do {visitante}",
        "empate": "empate",
    }


    classe_explicada = classes.get(
        shap["classe"],
        str(shap["classe"]),
    )


    st.info(
        f"Resultado explicado: {classe_explicada}. "
        f"Probabilidade base do modelo: "
        f"{formatar_pct(shap['valor_base'])}."
    )


    contrib["valor_shap"] = pd.to_numeric(
        contrib["valor_shap"],
        errors="coerce",
    )

    contrib = contrib.dropna(
        subset=["valor_shap"]
    )

    contrib["impacto_absoluto"] = (
        contrib["valor_shap"].abs()
    )

    contrib = contrib.sort_values(
        "impacto_absoluto",
        ascending=False,
    )

    contrib = contrib.loc[
        contrib["impacto_absoluto"] > 0
    ].head(10).copy()


    contrib["efeito"] = contrib[
        "valor_shap"
    ].map(
        lambda valor: (
            "Aumenta a probabilidade"
            if valor > 0
            else "Diminui a probabilidade"
        )
    )


    if not contrib.empty:

        grafico = (
            alt.Chart(contrib)
            .mark_bar(height=20)
            .encode(
                y=alt.Y(
                    "feature:N",
                    title=None,
                    sort=contrib["feature"].tolist(),
                ),
                x=alt.X(
                    "valor_shap:Q",
                    title="Impacto na probabilidade",
                    axis=alt.Axis(
                        format="+.1%"
                    ),
                ),
                color=alt.Color(
                    "efeito:N",
                    scale=alt.Scale(
                        domain=[
                            "Aumenta a probabilidade",
                            "Diminui a probabilidade",
                        ],
                        range=[
                            COR_MANDANTE,
                            COR_CONTRA,
                        ],
                    ),
                    legend=alt.Legend(
                        orient="top",
                        title=None,
                    ),
                ),
                tooltip=[
                    alt.Tooltip(
                        "feature:N",
                        title="Fator",
                    ),
                    alt.Tooltip(
                        "valor_feature:Q",
                        title="Valor",
                    ),
                    alt.Tooltip(
                        "valor_shap:Q",
                        title="Impacto",
                        format="+.2%",
                    ),
                ],
            )
            .properties(
                height=max(
                    150,
                    36 * len(contrib),
                )
            )
        )

        regra_zero = (
            alt.Chart(
                pd.DataFrame({"zero": [0]})
            )
            .mark_rule(color="#71717A")
            .encode(x="zero:Q")
        )

        st.altair_chart(
            tema_grafico(
                grafico + regra_zero
            ),
            width="stretch",
        )

    else:

        st.info(
            "Nenhuma contribuição relevante disponível."
        )


    secao("Análise inteligente")


    positivos = contrib.loc[
        contrib["valor_shap"] > 0
    ].head(3)

    negativos = contrib.loc[
        contrib["valor_shap"] < 0
    ].head(3)


    with st.container(border=True):

        st.markdown(
            f"O Random Forest estima "
            f"**{formatar_pct(probs_rf['vitoria_mandante'])}** "
            f"de vitória do **{mandante}**, "
            f"**{formatar_pct(probs_rf['empate'])}** "
            f"de empate e "
            f"**{formatar_pct(probs_rf['vitoria_visitante'])}** "
            f"de vitória do **{visitante}**."
        )

        st.markdown(
            f"**Fatores que aumentam a probabilidade "
            f"de {classe_explicada}:**"
        )

        if positivos.empty:

            st.caption(
                "Nenhum fator entre os exibidos."
            )

        for _, linha in positivos.iterrows():

            st.markdown(
                f"- {linha['feature']}: "
                f"+{linha['valor_shap'] * 100:.2f} p.p."
            )

        st.markdown(
            f"**Fatores que diminuem a probabilidade "
            f"de {classe_explicada}:**"
        )

        if negativos.empty:

            st.caption(
                "Nenhum fator entre os exibidos."
            )

        for _, linha in negativos.iterrows():

            st.markdown(
                f"- {linha['feature']}: "
                f"{linha['valor_shap'] * 100:.2f} p.p."
            )


    st.caption(
        "As contribuições SHAP explicam exclusivamente "
        "o Random Forest. Não representam causas "
        "comprovadas do resultado nem explicam "
        "o Dixon-Coles."
    )


    secao("Desempenho científico dos modelos")


    with st.expander(
        "Random Forest V1 e Dixon-Coles V2"
    ):

        desempenho = pd.DataFrame({
            "Modelo": [
                "Random Forest V1",
                "Dixon-Coles V2.0.1",
            ],
            "Acurácia": [
                "50,92%",
                "50,00%",
            ],
            "Log loss": [
                "1,0164",
                "1,0073",
            ],
            "Brier score": [
                "0,6099",
                "0,6036",
            ],
            "Partidas avaliadas": [
                760,
                760,
            ],
        })

        st.dataframe(
            desempenho,
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Temporadas 2024/25 e 2025/26. "
            "O Dixon-Coles foi avaliado retrospectivamente "
            "com atualizações periódicas. "
            "Essas métricas não constituem uma avaliação "
            "independente dos modelos operacionais atuais."
        )


    st.divider()

    st.caption(
        "As previsões são estimativas probabilísticas "
        "e não garantem resultados futuros."
    )
