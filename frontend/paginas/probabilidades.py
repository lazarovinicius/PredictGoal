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
                f'{escape(rotulo)}</div>'
                f'<div class="pg-prob-valor">'
                f'{formatar_pct(valor)}</div>'
                f'{destaque}</div>'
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


    
    secao("Análise inteligente")

    with st.spinner("Analisando a partida..."):

        shap = dados.explicacao_shap(partida_id)

    contrib = shap["contribuicoes"].copy()

    contrib["valor_shap"] = pd.to_numeric(
        contrib["valor_shap"],
        errors="coerce",
    )

    classes = {
        "home_win": "vitoria_mandante",
        "away_win": "vitoria_visitante",
        "draw": "empate",
        "vitoria_mandante": "vitoria_mandante",
        "vitoria_visitante": "vitoria_visitante",
        "empate": "empate",
    }

    chave = classes.get(shap["classe"])

    resultados = {
        "vitoria_mandante": f"Vitória do {mandante}",
        "vitoria_visitante": f"Vitória do {visitante}",
        "empate": "Empate",
    }

    def simplificar_fator(feature):

        nome = str(feature).lower()

        if "elo" in nome:
            return (
                "A comparação da força das equipes "
                "favorece esse resultado."
            )

        if "classificação" in nome:
            return (
                "A situação das equipes na tabela "
                "favorece essa previsão."
            )

        if "saldo" in nome:
            return (
                "A diferença entre gols marcados "
                "e sofridos influencia a previsão."
            )

        if "pontos" in nome:
            return (
                "O desempenho das equipes nas "
                "partidas anteriores favorece "
                "esse resultado."
            )

        if "gols sofridos" in nome:
            return (
                "O desempenho defensivo das equipes "
                "favorece essa previsão."
            )

        if "gols marcados" in nome:
            return (
                "O desempenho ofensivo das equipes "
                "favorece esse resultado."
            )

        if "descanso" in nome or "dias desde" in nome:
            return (
                "O intervalo de descanso entre "
                "as partidas influencia a previsão."
            )

        if "confronto" in nome:
            return (
                "O histórico de confrontos entre "
                "as equipes favorece esse resultado."
            )

        if "forma" in nome or "recente" in nome:
            return (
                "O desempenho recente das equipes "
                "favorece essa previsão."
            )

        return None

    positivos = contrib.loc[
        contrib["valor_shap"] > 0
    ].sort_values(
        "valor_shap",
        ascending=False,
    )

    motivos = []

    for _, linha in positivos.iterrows():

        motivo = simplificar_fator(
            linha["feature"]
        )

        if motivo and motivo not in motivos:
            motivos.append(motivo)

        if len(motivos) == 3:
            break

    with st.container(border=True):

        st.caption("Previsão do Random Forest")

        if chave in resultados:

            st.markdown(
                f"### {resultados[chave]}"
            )

            st.markdown(
                f"## {formatar_pct(probs_rf[chave])}"
            )

            st.markdown(
                "**Por que essa previsão?**"
            )

            if motivos:

                for motivo in motivos:
                    st.markdown(f"- {motivo}")

            else:

                st.caption(
                    "Não há uma explicação simplificada "
                    "disponível para esta partida."
                )

        else:

            st.info(
                "Explicação indisponível."
            )

    st.caption(
        "Explicação baseada nos fatores identificados "
        "pelo SHAP no modelo Random Forest. "
        "A previsão não garante o resultado da partida."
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
