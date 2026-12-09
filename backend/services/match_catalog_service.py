import pandas as pd

from backend.services.match_feature_service import (
    load_match_catalog,
    find_match,
)


LEAGUE_NAME = "Premier League"


def listar_campeonatos():

    return [LEAGUE_NAME]


def listar_temporadas():

    matches = load_match_catalog()

    return sorted(
        matches["season"].unique().tolist(),
        reverse=True,
    )


def listar_partidas(
    data_inicio,
    data_fim,
    campeonatos=None,
):

    inicio = pd.Timestamp(data_inicio).normalize()
    fim = pd.Timestamp(data_fim).normalize()

    if pd.isna(inicio) or pd.isna(fim):
        raise ValueError("Data invalida.")

    if inicio > fim:
        raise ValueError("Intervalo de datas invalido.")

    matches = load_match_catalog()

    dates = pd.to_datetime(matches["date"]).dt.normalize()

    selected = matches.loc[
        (dates >= inicio)
        & (dates <= fim)
    ].copy()

    if (
        campeonatos is not None
        and LEAGUE_NAME not in campeonatos
    ):

        selected = selected.iloc[0:0].copy()

    result = pd.DataFrame({

        "partida_id": selected["match_id"],

        "data": pd.to_datetime(
            selected["date"]
        ).dt.date,

        "hora": None,

        "campeonato": LEAGUE_NAME,

        "mandante": selected["home_team"],

        "visitante": selected["away_team"],

        "estadio": None,
    })

    return result.sort_values(
        ["data", "partida_id"]
    ).reset_index(drop=True)


def obter_partida(partida_id):

    matches = load_match_catalog()

    match = find_match(
        matches,
        partida_id,
    )

    return {
        "partida_id": match.match_id,
        "data": pd.Timestamp(match.date).date(),
        "hora": None,
        "campeonato": LEAGUE_NAME,
        "mandante": match.home_team,
        "visitante": match.away_team,
        "estadio": None,
    }