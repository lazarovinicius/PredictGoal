import pandas as pd

from backend.services.match_feature_service import (
    load_match_catalog,
    find_match,
    get_pre_match_history,
)

from backend.features.team_form import (
    calculate_team_form,
    get_team_history,
)

from backend.features.home_away import (
    calculate_venue_form,
)

from backend.features.head_to_head import (
    get_head_to_head_history,
)


def get_recent_results(history, team, before_date, limit):

    matches = get_team_history(
        history,
        team,
        before_date,
    ).head(limit)

    results = []

    for match in matches.itertuples(index=False):

        if match.home_team == team:

            scored = match.home_goals
            conceded = match.away_goals

        else:

            scored = match.away_goals
            conceded = match.home_goals

        if scored > conceded:
            results.append("V")

        elif scored == conceded:
            results.append("E")

        else:
            results.append("D")

    return results


def build_venue_statistics(form):

    return {
        "jogos": form["games"],
        "vitorias": form["wins"],
        "empates": form["draws"],
        "derrotas": form["losses"],
        "gols_marcados": form["goals_scored"],
        "gols_sofridos": form["goals_conceded"],
        "aproveitamento": form["points_percentage"],
    }

def build_team_statistics(history, team, before_date):

    form = calculate_team_form(
        history,
        team,
        before_date,
        window=10,
    )

    home_form = calculate_venue_form(
        history,
        team,
        before_date,
        venue="home",
        window=10,
    )

    away_form = calculate_venue_form(
        history,
        team,
        before_date,
        venue="away",
        window=10,
    )

    return {
        "nome": team,

        "ultimos_5": get_recent_results(
            history,
            team,
            before_date,
            5,
        ),

        "ultimos_10": get_recent_results(
            history,
            team,
            before_date,
            10,
        ),

        "gols_marcados_media": form[
            "avg_goals_scored"
        ],

        "gols_sofridos_media": form[
            "avg_goals_conceded"
        ],

        "finalizacoes_media": None,

        "finalizacoes_no_alvo_media": None,

        "posse_media": None,

        "escanteios_media": None,

        "jogos_sem_sofrer_gol": form[
            "clean_sheets"
        ],

        "como_mandante": build_venue_statistics(
            home_form
        ),

        "como_visitante": build_venue_statistics(
            away_form
        ),
    }

def build_head_to_head(
    history,
    home_team,
    away_team,
    before_date,
    limit=6,
):

    matches = get_head_to_head_history(
        history,
        home_team,
        away_team,
        before_date,
    ).head(limit)

    result = pd.DataFrame({

        "data": pd.to_datetime(
            matches["date"]
        ).dt.date,

        "campeonato": "Premier League",

        "mandante": matches["home_team"],

        "visitante": matches["away_team"],

        "gols_mandante": matches["home_goals"],

        "gols_visitante": matches["away_goals"],
    })

    return result.reset_index(drop=True)

def estatisticas_partida(partida_id):

    matches = load_match_catalog()

    match = find_match(
        matches,
        partida_id,
    )

    before_date = pd.Timestamp(
        match.date
    ).normalize()

    history = get_pre_match_history(
        matches,
        before_date,
    )

    return {

        "mandante": build_team_statistics(
            history,
            match.home_team,
            before_date,
        ),

        "visitante": build_team_statistics(
            history,
            match.away_team,
            before_date,
        ),

        "confrontos_diretos": build_head_to_head(
            history,
            match.home_team,
            match.away_team,
            before_date,
        ),
    }