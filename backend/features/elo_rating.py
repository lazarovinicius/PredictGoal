import math

import pandas as pd


INITIAL_ELO = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 60.0


def expected_score(
    home_rating,
    away_rating,
    home_advantage=HOME_ADVANTAGE,
):
    """
    Calcula a pontuacao esperada do mandante.
    """

    difference = (
        away_rating
        - home_rating
        - home_advantage
    )

    return 1 / (
        1 + 10 ** (difference / 400)
    )


def update_ratings(
    home_rating,
    away_rating,
    home_goals,
    away_goals,
    k_factor=K_FACTOR,
    home_advantage=HOME_ADVANTAGE,
):
    """
    Atualiza os ratings das equipes
    depois de uma partida concluida.
    """

    if k_factor <= 0:
        raise ValueError(
            "O fator K deve ser positivo."
        )

    for goals in (home_goals, away_goals):

        if (
            not math.isfinite(goals)
            or goals < 0
            or goals % 1 != 0
        ):
            raise ValueError(
                "Placar invalido."
            )

    home_expected = expected_score(
        home_rating,
        away_rating,
        home_advantage,
    )

    if home_goals > away_goals:
        home_result = 1.0

    elif home_goals == away_goals:
        home_result = 0.5

    else:
        home_result = 0.0

    change = k_factor * (
        home_result - home_expected
    )

    new_home_rating = (
        home_rating + change
    )

    new_away_rating = (
        away_rating - change
    )

    return (
        new_home_rating,
        new_away_rating,
    )


def calculate_elo_ratings(
    matches,
    before_date,
    initial_elo=INITIAL_ELO,
    k_factor=K_FACTOR,
    home_advantage=HOME_ADVANTAGE,
):
    """
    Reconstrói os ratings Elo utilizando
    somente partidas anteriores a data.
    """

    before_date = pd.Timestamp(before_date)

    dates = pd.to_datetime(matches["date"])

    history = matches.loc[
        (dates < before_date)
        & (matches["status"] == "finished")
    ].copy()

    history["date"] = pd.to_datetime(
        history["date"]
    )

    history = history.sort_values(
        ["date", "match_id"]
    )

    ratings = {}

    for match in history.itertuples(index=False):

        home_team = match.home_team
        away_team = match.away_team

        if home_team == away_team:
            raise ValueError(
                "Equipes iguais na partida."
            )

        home_rating = ratings.get(
            home_team,
            initial_elo,
        )

        away_rating = ratings.get(
            away_team,
            initial_elo,
        )

        new_home, new_away = update_ratings(
            home_rating,
            away_rating,
            match.home_goals,
            match.away_goals,
            k_factor,
            home_advantage,
        )

        ratings[home_team] = new_home
        ratings[away_team] = new_away

    return ratings


def calculate_elo_features(
    matches,
    home_team,
    away_team,
    before_date,
    initial_elo=INITIAL_ELO,
    k_factor=K_FACTOR,
    home_advantage=HOME_ADVANTAGE,
):
    """
    Gera as caracteristicas Elo
    anteriores a partida analisada.
    """

    if home_team == away_team:
        raise ValueError(
            "As equipes devem ser diferentes."
        )

    ratings = calculate_elo_ratings(
        matches,
        before_date,
        initial_elo,
        k_factor,
        home_advantage,
    )

    home_rating = ratings.get(
        home_team,
        initial_elo,
    )

    away_rating = ratings.get(
        away_team,
        initial_elo,
    )

    home_expected = expected_score(
        home_rating,
        away_rating,
        home_advantage,
    )

    features = {
        "home_elo": home_rating,

        "away_elo": away_rating,

        "elo_difference": (
            home_rating - away_rating
        ),

        "elo_adjusted_difference": (
            home_rating
            + home_advantage
            - away_rating
        ),

        "home_elo_expected_score": (
            home_expected
        ),

        "away_elo_expected_score": (
            1 - home_expected
        ),

        "home_elo_has_history": int(
            home_team in ratings
        ),

        "away_elo_has_history": int(
            away_team in ratings
        ),
    }

    return features


def get_elo_ranking(
    matches,
    before_date,
    season=None,
):
    """
    Retorna o ranking Elo das equipes.
    """

    ratings = calculate_elo_ratings(
        matches,
        before_date,
    )

    if season is not None:

        season_matches = matches.loc[
            matches["season"] == season
        ]

        if season_matches.empty:
            raise ValueError(
                f"Temporada nao encontrada: {season}"
            )

        teams = (
            set(season_matches["home_team"])
            | set(season_matches["away_team"])
        )

    else:

        teams = set(ratings)

    records = []

    for team in teams:

        records.append({
            "team": team,
            "elo": ratings.get(
                team,
                INITIAL_ELO,
            ),
        })

    ranking = pd.DataFrame(
        records,
        columns=["team", "elo"],
    )

    ranking = ranking.sort_values(
        ["elo", "team"],
        ascending=[False, True],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "position",
        range(1, len(ranking) + 1),
    )

    return ranking
