from backend.services.match_catalog_service import (
    listar_campeonatos,
    listar_temporadas,
    listar_partidas,
    obter_partida,
)

from backend.services.statistics_service import (
    estatisticas_partida,
)

from backend.services.probability_service import (
    probabilidades,
)

from backend.services.shap_service import (
    explicacao_shap,
)

from backend.services.model_metrics_service import (
    metricas_modelo,
)


USANDO_DADOS_FALSOS = False

MODO_DEMONSTRACAO_HISTORICA = False

TEMPORADA_ATUAL_DISPONIVEL = True

DADOS_ATUAIS_PROVISORIOS = True

PUBLICACAO_AUTORIZADA = False

__all__ += [
    "DADOS_ATUAIS_PROVISORIOS",
    "PUBLICACAO_AUTORIZADA",
]


__all__ = [

    "listar_campeonatos",
    "listar_temporadas",
    "listar_partidas",
    "obter_partida",
    "estatisticas_partida",
    "probabilidades",
    "explicacao_shap",
    "metricas_modelo",
    "USANDO_DADOS_FALSOS",
    "MODO_DEMONSTRACAO_HISTORICA",
    "TEMPORADA_ATUAL_DISPONIVEL",
]

from backend.operational.dixon_coles_service import (
    probabilidades_dixon_coles,
    comparar_modelos,
)

__all__ += [
    "probabilidades_dixon_coles",
    "comparar_modelos",
]