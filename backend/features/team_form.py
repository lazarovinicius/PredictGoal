import pandas as pd


def get_team_history(matches, team, before_date):
    """
    Retorna somente partidas da equipe realizadas
    antes da data da partida analisada.
    """

    before_date = pd.Timestamp(before_date)

    dates = pd.to_datetime(matches["date"])

    history = matches.loc[
        (dates < before_date)
        & (
            (matches["home_team"] == team)
            | (matches["away_team"] == team)
        )
    ].copy()

    history["date"] = pd.to_datetime(
        history["date"]
    )

    history = history.sort_values(
        ["date", "match_id"],
        ascending=False,
    )

    return history


def calculate_team_form(
    matches,
    team,
    before_date,
    window=5,
):
    """
    Calcula o desempenho da equipe nos ultimos
    N jogos anteriores a partida analisada.
    """

    if window <= 0:
        raise ValueError(
            "A janela deve ser maior que zero."
        )

    history = get_team_history(
        matches,
        team,
        before_date,
    ).head(window)

    games = len(history)

    stats = {
        "games": games,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "goals_scored": 0,
        "goals_conceded": 0,
        "goal_difference": 0,
        "avg_goals_scored": None,
        "avg_goals_conceded": None,
        "points": 0,
        "points_per_game": None,
        "win_rate": None,
        "draw_rate": None,
        "loss_rate": None,
        "points_percentage": None,
        "clean_sheets": 0,
        "games_scored": 0,
        "games_without_scoring": 0,
        "clean_sheet_rate": None,
        "scoring_rate": None,
        "days_since_last_match": None,
    }

    if games == 0:
        return stats

    for match in history.itertuples(index=False):

        if match.home_team == team:
            goals_scored = match.home_goals
            goals_conceded = match.away_goals
        else:
            goals_scored = match.away_goals
            goals_conceded = match.home_goals

        stats["goals_scored"] += goals_scored
        stats["goals_conceded"] += goals_conceded

        if goals_scored > goals_conceded:
            stats["wins"] += 1
            stats["points"] += 3

        elif goals_scored == goals_conceded:
            stats["draws"] += 1
            stats["points"] += 1

        else:
            stats["losses"] += 1

        if goals_conceded == 0:
            stats["clean_sheets"] += 1

        if goals_scored > 0:
            stats["games_scored"] += 1
        else:
            stats["games_without_scoring"] += 1

    stats["goal_difference"] = (
        stats["goals_scored"]
        - stats["goals_conceded"]
    )

    stats["avg_goals_scored"] = (
        stats["goals_scored"] / games
    )

    stats["avg_goals_conceded"] = (
        stats["goals_conceded"] / games
    )

    stats["points_per_game"] = (
        stats["points"] / games
    )

    stats["win_rate"] = (
        stats["wins"] / games
    )

    stats["draw_rate"] = (
        stats["draws"] / games
    )

    stats["loss_rate"] = (
        stats["losses"] / games
    )

    stats["points_percentage"] = (
        stats["points"] / (games * 3)
    )

    stats["clean_sheet_rate"] = (
        stats["clean_sheets"] / games
    )

    stats["scoring_rate"] = (
        stats["games_scored"] / games
    )

    last_match_date = history.iloc[0]["date"]

    stats["days_since_last_match"] = (
        pd.Timestamp(before_date) - last_match_date
    ).days

    return stats


def calculate_recent_form(
    matches,
    team,
    before_date,
    windows=(5, 10),
):
    """
    Consolida as estatisticas das diferentes
    janelas de desempenho recente.
    """

    features = {}

    for window in windows:

        stats = calculate_team_form(
            matches,
            team,
            before_date,
            window,
        )

        for name, value in stats.items():

            feature_name = f"last_{window}_{name}"

            features[feature_name] = value

    return features
