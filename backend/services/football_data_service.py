
import pandas as pd
import streamlit as st

from backend.collectors.football_api import (
    coletar_partidas,
    extrair_estatisticas,
)

from backend.preprocessing.team_names import (
    normalize_team,
)

import time
from threading import RLock

def atualizar_dados_football():

    partidas = coletar_partidas()
    estatisticas = extrair_estatisticas(partidas)

    partidas["home_team"] = partidas[
        "home_club_name"
    ].map(normalize_team)

    partidas["away_team"] = partidas[
        "away_club_name"
    ].map(normalize_team)

    partidas["date"] = pd.to_datetime(
        partidas["kickoff_brasilia"].dt.date
    )

    for coluna in ("home_team", "away_team"):
        estatisticas[coluna] = estatisticas[
            coluna
        ].map(normalize_team)

    estatisticas["date"] = pd.to_datetime(
        estatisticas["date"]
    )

    if len(partidas) != 380:
        raise ValueError(
            "Temporada com quantidade inesperada de partidas."
        )

    if partidas.duplicated(
        ["home_team", "away_team"]
    ).any():
        raise ValueError(
            "Confrontos duplicados na temporada."
        )

    return partidas, estatisticas


@st.cache_resource
def estado_football():

    return {
        "dados": None,
        "atualizado_em": 0,
        "proxima_tentativa": 0,
        "desatualizado": False,
        "lock": RLock(),
    }


def carregar_dados_football():

    estado = estado_football()

    with estado["lock"]:

        agora = time.time()

        if estado["dados"] is not None:

            idade = agora - estado["atualizado_em"]

            if (
                idade < 21600
                or agora < estado["proxima_tentativa"]
            ):
                partidas, estatisticas = estado["dados"]

                return (
                    partidas.copy(deep=True),
                    estatisticas.copy(deep=True),
                )

        if agora < estado["proxima_tentativa"]:
            raise RuntimeError(
                "Football API temporariamente indisponível."
            )

        try:

            partidas, estatisticas = atualizar_dados_football()

            estado["dados"] = (
                partidas,
                estatisticas,
            )

            estado["atualizado_em"] = time.time()
            estado["proxima_tentativa"] = 0
            estado["desatualizado"] = False

        except Exception:

            estado["proxima_tentativa"] = time.time() + 3600
            estado["desatualizado"] = True

            if estado["dados"] is None:
                raise

        partidas, estatisticas = estado["dados"]

        return (
            partidas.copy(deep=True),
            estatisticas.copy(deep=True),
        )



def carregar_horarios_football():

    partidas, _ = carregar_dados_football()

    horarios = {}

    for partida in partidas.itertuples(index=False):

        timestamp = partida.kickoff_brasilia

        chave = (
            partida.date.date(),
            partida.home_team,
            partida.away_team,
        )

        horarios[chave] = {
            "data": timestamp.date(),
            "hora": timestamp.time(),
        }

    return horarios


def adaptar_partidas_football():

    from backend.preprocessing.build_dataset import (
        create_match_id,
        get_result,
        get_target,
    )

    partidas, _ = carregar_dados_football()

    from backend.preprocessing.build_operational_dataset import (
        load_openfootball_matches,
    )

    calendario = load_openfootball_matches()

    rodadas = {
        chave: dados["round"]
        for chave, dados in calendario.items()
    }

    registros = []

    for partida in partidas.itertuples(index=False):

        season = "2026-27"

        finalizada = partida.match_status == "finished"

        home_goals = partida.home_goals if finalizada else None
        away_goals = partida.away_goals if finalizada else None

        if finalizada:
            if pd.isna(home_goals) or pd.isna(away_goals):
                raise ValueError("Partida finalizada sem placar.")

            home_goals = int(home_goals)
            away_goals = int(away_goals)

            result = get_result(home_goals, away_goals)
            target = get_target(result)
            total_goals = home_goals + away_goals

        else:
            result = None
            target = None
            total_goals = None

        registros.append({
            "match_id": create_match_id(
                season,
                partida.home_team,
                partida.away_team,
            ),
            "api_match_id": partida.match_id,
            "season": season,
            "round": rodadas[
                (partida.home_team, partida.away_team)
            ],
            "date": partida.date,
            "original_date": partida.date,
            "date_corrected": False,
            "home_team": partida.home_team,
            "away_team": partida.away_team,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "total_goals": total_goals,
            "result": result,
            "target": target,
            "status": partida.match_status,
            "source": "football_api",
        })

    df = pd.DataFrame(registros)

    if df["match_id"].duplicated().any():
        raise ValueError("Identificadores duplicados.")

    return df


def adaptar_estatisticas_football():

    from backend.preprocessing.build_dataset import (
        create_match_id,
    )

    _, estatisticas = carregar_dados_football()

    estatisticas = estatisticas.copy()

    estatisticas["match_id"] = [
        create_match_id("2026-27", home, away)
        for home, away in zip(
            estatisticas["home_team"],
            estatisticas["away_team"],
        )
    ]

    return estatisticas
