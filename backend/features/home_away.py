from backend.features.team_form import (
    get_team_history,
    calculate_team_form,
)


def get_venue_history(
    matches,
    team,
    before_date,
    venue,
):
    """
    Retorna o historico anterior a partida,
    considerando apenas jogos em casa ou fora.
    """

    if venue not in ("home", "away"):
        raise ValueError(
            "O local deve ser 'home' ou 'away'."
        )

    history = get_team_history(
        matches,
        team,
        before_date,
    )

    if venue == "home":

        history = history.loc[
            history["home_team"] == team
        ].copy()

    else:

        history = history.loc[
            history["away_team"] == team
        ].copy()

    return history


def calculate_venue_form(
    matches,
    team,
    before_date,
    venue,
    window=5,
):
    """
    Calcula o desempenho recente da equipe
    em uma condicao especifica.
    """

    if window <= 0:
        raise ValueError(
            "A janela deve ser maior que zero."
        )

    history = get_venue_history(
        matches,
        team,
        before_date,
        venue,
    )

    stats = calculate_team_form(
        history,
        team,
        before_date,
        window,
    )

    return stats


def calculate_home_away_form(
    matches,
    team,
    before_date,
    window=5,
):
    """
    Consolida o desempenho como mandante
    e como visitante.
    """

    features = {}

    for venue in ("home", "away"):

        stats = calculate_venue_form(
            matches,
            team,
            before_date,
            venue,
            window,
        )

        for name, value in stats.items():

            feature_name = (
                f"{venue}_last_{window}_{name}"
            )

            features[feature_name] = value

    return features


def calculate_match_venue_features(
    matches,
    home_team,
    away_team,
    before_date,
    window=5,
):
    """
    Calcula as caracteristicas relevantes
    para os mandantes e visitantes de um jogo.
    """

    if home_team == away_team:
        raise ValueError(
            "As equipes devem ser diferentes."
        )

    home_stats = calculate_venue_form(
        matches,
        home_team,
        before_date,
        venue="home",
        window=window,
    )

    away_stats = calculate_venue_form(
        matches,
        away_team,
        before_date,
        venue="away",
        window=window,
    )

    features = {}

    for name, value in home_stats.items():

        features[
            f"home_venue_last_{window}_{name}"
        ] = value

    for name, value in away_stats.items():

        features[
            f"away_venue_last_{window}_{name}"
        ] = value

    return features
