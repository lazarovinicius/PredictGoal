# PredictGoal

Sistema Inteligente de Análise e Previsão de Futebol utilizando
Machine Learning e Inteligência Artificial Explicável (XAI).

## Sobre o projeto

O PredictGoal é uma plataforma web desenvolvida como projeto
acadêmico, com o objetivo de analisar dados históricos de futebol,
prever resultados de partidas e explicar os fatores que
influenciam o favoritismo das equipes.

## Funcionalidades previstas

- Listagem de partidas por data e campeonato.
- Seleção de partidas para análise.
- Comparação estatística entre equipes.
- Desempenho nos últimos 5 e 10 jogos.
- Histórico de confrontos diretos.
- Desempenho como mandante e visitante.
- Estatísticas ofensivas e defensivas.
- Probabilidades de vitória, empate e derrota.
- Explicação das previsões utilizando SHAP.
- Avaliação do desempenho do modelo.

## Tecnologias

- Python 3.13
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- SHAP
- Streamlit
- Requests
- Joblib
- Pytest
- Git e GitHub

## Estrutura do projeto

    PredictGoal/
    ├── backend/
    ├── frontend/
    ├── data/
    ├── models/
    ├── tests/
    ├── docs/
    ├── .env.example
    ├── .gitignore
    ├── requirements.txt
    └── README.md

## Divisão do desenvolvimento

### Machine Learning e Backend

- Coleta e tratamento de dados.
- Engenharia de atributos.
- Treinamento e avaliação dos modelos.
- Geração de probabilidades.
- Explicabilidade das previsões.

### Frontend

- Desenvolvimento da interface web.
- Listagem e filtros de partidas.
- Apresentação das estatísticas.
- Exibição das probabilidades.
- Apresentação das explicações do modelo.

## Instalação no Windows (CMD)

    git clone https://github.com/lazarovinicius/PredictGoal.git
    cd PredictGoal
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

## Executar a interface

Na raiz do repositório, com o ambiente virtual ativo:

    streamlit run frontend/app.py

Por enquanto a interface usa dados de demonstração (`frontend/mock_data.py`).
O formato que o backend deve entregar está descrito em `frontend/dados.py`.

## Testes

    python -m pytest

## Branches

- main: versão estável.
- machine-learning: desenvolvimento do backend e IA.
- frontend: desenvolvimento da interface web.

## Status

Projeto em desenvolvimento.

## Aviso

As previsões são estimativas probabilísticas produzidas por
modelos de Machine Learning e não garantem resultados futuros.
