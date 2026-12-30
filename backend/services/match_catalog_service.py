import pandas as pd

from backend.services.match_feature_service import (
    load_match_catalog,
    find_match,
)

from backend.services.match_schedule_service import (
    load_match_schedule,
    get_match_schedule,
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

    columns = [
        "partida_id",
        "data",
        "hora",
        "campeonato",
        "mandante",
        "visitante",
        "estadio",
        "status",
        "gols_mandante",
        "gols_visitante",
        "api_match_id",
    ]

    if (
        campeonatos is not None
        and LEAGUE_NAME not in campeonatos
    ):
        return pd.DataFrame(columns=columns)

    matches = load_match_catalog()

    schedule = load_match_schedule()

    records = []

    for match in matches.itertuples(index=False):

        timing = get_match_schedule(
            match.date,
            match.home_team,
            match.away_team,
            schedule=schedule,
        )

        date = pd.Timestamp(timing["data"])

        if not inicio <= date <= fim:
            continue

        records.append({

            "partida_id": match.match_id,

            "data": timing["data"],

            "hora": timing["hora"],

            "campeonato": LEAGUE_NAME,

            "mandante": match.home_team,

            "visitante": match.away_team,

            "estadio": None,

            "status": match.status,

            "gols_mandante": (
                int(match.home_goals)
                if pd.notna(match.home_goals)
                else None
            ),

            "gols_visitante": (
                int(match.away_goals)
                if pd.notna(match.away_goals)
                else None
            ),

            "api_match_id": (
                match.api_match_id
                if pd.notna(getattr(match, "api_match_id", None))
                else None
            ),
        })

    result = pd.DataFrame(
        records,
        columns=columns,
    )

    return result.sort_values(
        ["data", "hora", "partida_id"],
        na_position="last",
    ).reset_index(drop=True)


def obter_partida(partida_id):

    matches = load_match_catalog()

    match = find_match(
        matches,
        partida_id,
    )

    timing = get_match_schedule(
        match.date,
        match.home_team,
        match.away_team,
    )

    return {

        "partida_id": match.match_id,

        "data": timing["data"],

        "hora": timing["hora"],

        "campeonato": LEAGUE_NAME,

        "mandante": match.home_team,

        "visitante": match.away_team,

        "estadio": None,

        "status": match.status,

        "gols_mandante": (
                int(match.home_goals)
                if pd.notna(match.home_goals)
                else None
            ),

        "gols_visitante": (
                int(match.away_goals)
                if pd.notna(match.away_goals)
                else None
            ),

        "api_match_id": (
                match.api_match_id
                if pd.notna(getattr(match, "api_match_id", None))
                else None
            ),
    }