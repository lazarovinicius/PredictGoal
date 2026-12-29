"""Ponto unico de acesso aos dados do PredictGoal."""

from backend.api import (
    listar_campeonatos,
    listar_temporadas,
    listar_partidas,
    obter_partida,
    estatisticas_partida,
    probabilidades,
    explicacao_shap,
    metricas_modelo,
    probabilidades_dixon_coles,
    comparar_modelos,
    USANDO_DADOS_FALSOS,
    MODO_DEMONSTRACAO_HISTORICA,
    TEMPORADA_ATUAL_DISPONIVEL,
    DADOS_ATUAIS_PROVISORIOS,
    PUBLICACAO_AUTORIZADA,
)