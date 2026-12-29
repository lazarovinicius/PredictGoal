"""Dados falsos para desenvolver o frontend sem depender do backend.

Cada função aqui segue o contrato descrito em ``frontend/dados.py``.
Quando o backend estiver pronto, ele deve oferecer funções com os
mesmos nomes e o mesmo formato de retorno.

Os valores são gerados de forma determinística a partir do id da
partida, então a mesma partida sempre mostra os mesmos números.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

import pandas as pd

CAMPEONATOS: dict[str, list[str]] = {
    "Brasileirão Série A": [
        "Flamengo", "Palmeiras", "Corinthians", "São Paulo",
        "Grêmio", "Internacional", "Atlético-MG", "Fluminense",
    ],
    "Premier League": [
        "Arsenal", "Chelsea", "Liverpool", "Manchester City",
        "Manchester United", "Tottenham", "Newcastle", "Aston Villa",
    ],
    "La Liga": [
        "Real Madrid", "Barcelona", "Atlético de Madrid", "Sevilla",
        "Real Sociedad", "Villarreal", "Valencia", "Athletic Bilbao",
    ],
}

FEATURES = [
    "Média de gols marcados (últimos 10)",
    "Média de gols sofridos (últimos 10)",
    "Pontos nos últimos 5 jogos",
    "Aproveitamento como mandante",
    "Aproveitamento como visitante",
    "Vitórias em confrontos diretos",
    "Finalizações no alvo por jogo",
    "Posse de bola média",
    "Diferença na tabela",
    "Dias de descanso",
]

_HORARIOS = [time(16, 0), time(18, 30), time(19, 0), time(21, 30)]
_DIAS_ANTES = 7
_DIAS_DEPOIS = 21


def _rng(*chave: object) -> random.Random:
    return random.Random("|".join(map(str, chave)))


def _gerar_partidas(hoje: date) -> pd.DataFrame:
    linhas = []
    for campeonato, times in CAMPEONATOS.items():
        for deslocamento in range(-_DIAS_ANTES, _DIAS_DEPOIS + 1, 3):
            dia = hoje + timedelta(days=deslocamento)
            rng = _rng(campeonato, dia.isoformat())
            embaralhados = times[:]
            rng.shuffle(embaralhados)
            for i in range(0, len(embaralhados), 2):
                mandante, visitante = embaralhados[i], embaralhados[i + 1]
                linhas.append({
                    "partida_id": f"{dia:%Y%m%d}-{mandante}-{visitante}"
                    .lower().replace(" ", "_"),
                    "data": dia,
                    "hora": rng.choice(_HORARIOS),
                    "campeonato": campeonato,
                    "mandante": mandante,
                    "visitante": visitante,
                    "estadio": f"Estádio do {mandante}",
                })
    return pd.DataFrame(linhas)


_PARTIDAS = _gerar_partidas(date.today())


# ----------------------------------------------------------------------
# Funções do contrato
# ----------------------------------------------------------------------

def listar_campeonatos() -> list[str]:
    return list(CAMPEONATOS)


def listar_partidas(
    data_inicio: date,
    data_fim: date,
    campeonatos: list[str] | None = None,
) -> pd.DataFrame:
    df = _PARTIDAS[(_PARTIDAS["data"] >= data_inicio) & (_PARTIDAS["data"] <= data_fim)]
    if campeonatos:
        df = df[df["campeonato"].isin(campeonatos)]
    return df.sort_values(["data", "hora", "campeonato"]).reset_index(drop=True)


def obter_partida(partida_id: str) -> dict:
    linha = _PARTIDAS[_PARTIDAS["partida_id"] == partida_id]
    if linha.empty:
        raise KeyError(f"Partida não encontrada: {partida_id}")
    return linha.iloc[0].to_dict()


def _forma(rng: random.Random, n: int, forca: float) -> list[str]:
    pesos = [0.25 + forca, 0.27, 0.48 - forca]
    return rng.choices(["V", "E", "D"], weights=pesos, k=n)


def _estatisticas_time(rng: random.Random, forca: float) -> dict:
    return {
        "ultimos_5": _forma(rng, 5, forca),
        "ultimos_10": _forma(rng, 10, forca),
        "gols_marcados_media": round(rng.uniform(0.8, 2.2) + forca, 2),
        "gols_sofridos_media": round(rng.uniform(0.6, 1.8) - forca / 2, 2),
        "finalizacoes_media": round(rng.uniform(9, 17) + forca * 4, 1),
        "finalizacoes_no_alvo_media": round(rng.uniform(3, 6.5) + forca * 2, 1),
        "posse_media": round(rng.uniform(42, 60) + forca * 6, 1),
        "escanteios_media": round(rng.uniform(3.5, 7), 1),
        "jogos_sem_sofrer_gol": rng.randint(1, 5),
    }


def _desempenho_local(rng: random.Random, forca: float) -> dict:
    jogos = 10
    vitorias = max(0, min(jogos, round(rng.uniform(2, 6) + forca * 6)))
    empates = rng.randint(0, jogos - vitorias)
    derrotas = jogos - vitorias - empates
    return {
        "jogos": jogos,
        "vitorias": vitorias,
        "empates": empates,
        "derrotas": derrotas,
        "gols_marcados": rng.randint(8, 22),
        "gols_sofridos": rng.randint(5, 16),
        "aproveitamento": round((vitorias * 3 + empates) / (jogos * 3), 3),
    }


def _forcas(partida_id: str) -> tuple[float, float]:
    rng = _rng("forca", partida_id)
    return rng.uniform(-0.15, 0.2), rng.uniform(-0.15, 0.2)


def estatisticas_partida(partida_id: str) -> dict:
    partida = obter_partida(partida_id)
    forca_m, forca_v = _forcas(partida_id)
    rng = _rng("stats", partida_id)

    confrontos = []
    for i in range(6):
        dia = partida["data"] - timedelta(days=120 * (i + 1) + rng.randint(0, 60))
        casa = i % 2 == 0
        confrontos.append({
            "data": dia,
            "campeonato": partida["campeonato"],
            "mandante": partida["mandante"] if casa else partida["visitante"],
            "visitante": partida["visitante"] if casa else partida["mandante"],
            "gols_mandante": rng.randint(0, 3),
            "gols_visitante": rng.randint(0, 3),
        })

    return {
        "mandante": {
            "nome": partida["mandante"],
            **_estatisticas_time(rng, forca_m),
            "como_mandante": _desempenho_local(rng, forca_m),
        },
        "visitante": {
            "nome": partida["visitante"],
            **_estatisticas_time(rng, forca_v),
            "como_visitante": _desempenho_local(rng, forca_v - 0.08),
        },
        "confrontos_diretos": pd.DataFrame(confrontos),
    }


def probabilidades(partida_id: str) -> dict:
    forca_m, forca_v = _forcas(partida_id)
    bruto = {
        "vitoria_mandante": 0.42 + forca_m - forca_v / 2,
        "empate": 0.27,
        "vitoria_visitante": 0.31 + forca_v - forca_m / 2,
    }
    bruto = {k: max(v, 0.05) for k, v in bruto.items()}
    total = sum(bruto.values())
    return {k: round(v / total, 4) for k, v in bruto.items()}


def explicacao_shap(partida_id: str) -> dict:
    rng = _rng("shap", partida_id)
    forca_m, forca_v = _forcas(partida_id)
    vies = (forca_m - forca_v) / 2
    linhas = [
        {
            "feature": nome,
            "valor_feature": round(rng.uniform(0.3, 3.0), 2),
            "valor_shap": round(rng.gauss(vies / 3, 0.05), 4),
        }
        for nome in FEATURES
    ]
    df = pd.DataFrame(linhas)
    df = df.reindex(df["valor_shap"].abs().sort_values(ascending=False).index)
    return {
        "classe": "vitoria_mandante",
        "valor_base": 0.43,
        "contribuicoes": df.reset_index(drop=True),
    }


def metricas_modelo() -> dict:
    return {
        "modelo": "Random Forest",
        "acuracia": 0.534,
        "log_loss": 0.982,
        "brier_score": 0.196,
        "partidas_treino": 4180,
        "partidas_teste": 1045,
        "atualizado_em": datetime.combine(date.today(), time(6, 0)),
    }
