"""Ponto único de acesso aos dados do frontend.

As telas importam tudo daqui, nunca direto do mock ou do backend.
Para usar o backend real, troque o import abaixo por algo como
``from backend.api import *``. As telas não precisam mudar.

Contrato que o backend deve cumprir
-----------------------------------
listar_campeonatos() -> list[str]

listar_partidas(data_inicio: date, data_fim: date,
                campeonatos: list[str] | None) -> DataFrame
    colunas: partida_id (str), data (date), hora (time), campeonato,
             mandante, visitante, estadio

obter_partida(partida_id) -> dict com as mesmas chaves de uma linha acima

estatisticas_partida(partida_id) -> dict
    "mandante" / "visitante": {
        nome, ultimos_5 (lista "V"/"E"/"D", mais recente primeiro),
        ultimos_10, gols_marcados_media, gols_sofridos_media,
        finalizacoes_media, finalizacoes_no_alvo_media, posse_media,
        escanteios_media, jogos_sem_sofrer_gol,
        "como_mandante" (só no mandante) / "como_visitante" (só no visitante): {
            jogos, vitorias, empates, derrotas,
            gols_marcados, gols_sofridos, aproveitamento (0 a 1)
        }
    }
    "confrontos_diretos": DataFrame com data, campeonato, mandante,
        visitante, gols_mandante, gols_visitante

probabilidades(partida_id) -> dict
    vitoria_mandante, empate, vitoria_visitante (0 a 1, somam 1)

explicacao_shap(partida_id) -> dict
    classe: str (classe explicada, ex. "vitoria_mandante")
    valor_base: float (probabilidade média do modelo para essa classe)
    contribuicoes: DataFrame com feature, valor_feature, valor_shap
        (valor_shap > 0 aumenta a probabilidade da classe)

metricas_modelo() -> dict
    modelo, acuracia, log_loss, brier_score, partidas_treino,
    partidas_teste, atualizado_em (datetime)
"""

from mock_data import (  # noqa: F401
    estatisticas_partida,
    explicacao_shap,
    listar_campeonatos,
    listar_partidas,
    metricas_modelo,
    obter_partida,
    probabilidades,
)

USANDO_DADOS_FALSOS = True
