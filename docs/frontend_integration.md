# PredictGoal — Integração Backend e Frontend

## 1. Objetivo

Este documento apresenta o contrato de comunicação
entre o backend do PredictGoal e o frontend
desenvolvido utilizando Streamlit.

## 2. Responsabilidades do backend

- Coleta e processamento dos dados.
- Engenharia de características.
- Previsões utilizando Random Forest.
- Explicabilidade utilizando SHAP.
- Geração de análises em português.
- Validação das probabilidades.
- Identificação da qualidade dos dados.

## 3. Responsabilidades do frontend

- Exibir as partidas disponíveis.
- Permitir a seleção de uma partida.
- Apresentar as estatísticas das equipes.
- Exibir as três probabilidades.
- Apresentar os fatores favoráveis e desfavoráveis.
- Exibir as explicações estatísticas.
- Informar as limitações do modelo.
- Tratar erros e estados de carregamento.

## 4. Serviço de previsão

Arquivo:

backend/services/prediction_service.py

Funções principais:

- predict_match(match_data, top_n=5)
- predict_match_json(match_data, top_n=5)

A primeira retorna um dicionário Python.

A segunda retorna uma string JSON.

O parâmetro match_data deve ser um DataFrame
contendo exatamente uma partida, seus metadados
e as 245 características originais.

## 5. Contrato de comunicação

Versão do contrato: 1.0.0

Campos principais:

| Campo | Descrição |
|---|---|
| schema_version | Versão do contrato |
| match | Identificação da partida |
| model | Informações do modelo |
| prediction | Probabilidades |
| explanation | Explicações em português |
| data_quality | Qualidade dos dados |
| validation | Validação matemática |
| limitations | Limitações do modelo |

## 6. Classes de previsão

| Identificador | Resultado |
|---|---|
| home_win | Vitória do mandante |
| draw | Empate |
| away_win | Vitória do visitante |

As probabilidades originais variam entre 0 e 1.

O campo prediction.percentages apresenta
os valores na escala de 0 a 100.

O frontend não deve multiplicar novamente
esses valores por 100.

Quando houver igualdade exata entre as maiores
probabilidades, predicted_class será None.

O campo tied_classes identifica as classes
com a maior probabilidade.

## 7. Exemplo de integração

Exemplo utilizando uma partida histórica
do conjunto de treinamento:

```python
from backend.ml.freeze_model import (
    prepare_final_split,
)

from backend.services.prediction_service import (
    predict_match,
)

data = prepare_final_split()

match = data["train"].iloc[[2500]]

response = predict_match(match)

print(response["match"])

print(response["prediction"]["percentages"])

print(response["explanation"]["summary"])
```

Este exemplo possui finalidade demonstrativa.

A consulta de partidas atuais pelo identificador
será implementada posteriormente.

## 8. Exemplo com Streamlit

```python
import streamlit as st

def render_prediction(response):

    match = response["match"]

    st.subheader(
        f"{match['home_team']} x "
        f"{match['away_team']}"
    )

    percentages = response[
        "prediction"
    ]["percentages"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        match["home_team"],
        f"{percentages['home_win']:.2f}%"
    )

    col2.metric(
        "Empate",
        f"{percentages['draw']:.2f}%"
    )

    col3.metric(
        match["away_team"],
        f"{percentages['away_win']:.2f}%"
    )

    st.write(
        response["explanation"]["summary"]
    )

    st.info(
        response["data_quality"]["description"]
    )

    st.warning(
        response["limitations"]
    )
```

## 9. Explicações individuais

As explicações de cada resultado estão disponíveis
em response["explanation"]["outcomes"].

Cada classe contém:

- outcome
- probability
- base_probability
- total_contribution_pp
- positive_factors
- negative_factors
- categories

Os fatores e categorias são apresentados
como listas de textos em português.

O frontend pode organizar essas informações
em abas ou seções expansíveis.

## 10. Qualidade dos dados

O campo data_quality contém:

- original_features
- missing_features
- available_features
- completeness_percentage
- description

A completude representa a disponibilidade
das características, não a confiança do modelo.

## 11. Dependências locais

Para executar previsões reais, é necessário:

- Ambiente virtual configurado.
- Dependências do requirements.txt instaladas.
- Modelo Random Forest V1.0.0 original.
- Dados processados necessários à partida.

O modelo deve estar localizado em:

models/premier_league/random_forest.joblib

O artefato do modelo e os dados processados
não são enviados automaticamente pelo GitHub.

A transferência desses arquivos deverá ser
organizada entre os desenvolvedores, respeitando
as permissões de utilização das fontes.

Não executar novamente a avaliação final
para recriar o modelo original.

## 12. Recomendações

O frontend não deve:

- Retreinar o modelo.
- Alterar as probabilidades recebidas.
- Recalcular as contribuições SHAP.
- Apresentar previsões como resultados garantidos.
- Confundir completude com confiança.
- Permitir combinações arbitrárias de equipes.

## 13. Estado atual

O serviço de previsão está implementado.

O contrato JSON foi validado por testes
automatizados.

O modelo permanece na versão 1.0.0.

A suíte completa possui 116 testes aprovados.

Ainda estão pendentes:

- Consulta de partidas pelo identificador.
- Integração da temporada atual.
- Geração de características para jogos futuros.
- Integração definitiva com o frontend.
- Disponibilização das contribuições numéricas
  detalhadas para visualizações.

O modelo V1.0.0 possui limitações na classificação
de empates como resultado mais provável.

## 14. Custos

O backend executa as previsões e explicações
localmente, sem depender de APIs pagas
de inteligência artificial.