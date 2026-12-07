import pandas as pd


def calculate_standings(
    matches,
    season,
    before_date,
):
    """
    Reconstrói a classificação de uma temporada
    utilizando somente partidas anteriores
    à data analisada.
    """

    before_date = pd.Timestamp(before_date)

    season_matches = matches.loc[
        matches["season"] == season
    ].copy()

    if season_matches.empty:
        raise ValueError(
            f"Temporada não encontrada: {season}"
        )

    teams = sorted(
        set(season_matches["home_team"])
        | set(season_matches["away_team"])
    )

    standings = {}

    for team in teams:

        standings[team] = {
            "team": team,
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_scored": 0,
            "goals_conceded": 0,
            "goal_difference": 0,
            "points": 0,
        }

    season_matches["date"] = pd.to_datetime(
        season_matches["date"]
    )

    history = season_matches.loc[
        (season_matches["date"] < before_date)
        & (season_matches["status"] == "finished")
    ].copy()

    history = history.sort_values(
        ["date", "match_id"]
    )

    for match in history.itertuples(index=False):

        home = standings[match.home_team]
        away = standings[match.away_team]

        home_goals = int(match.home_goals)
        away_goals = int(match.away_goals)

        home["games"] += 1
        away["games"] += 1

        home["goals_scored"] += home_goals
        home["goals_conceded"] += away_goals

        away["goals_scored"] += away_goals
        away["goals_conceded"] += home_goals

        if home_goals > away_goals:

            home["wins"] += 1
            home["points"] += 3

            away["losses"] += 1

        elif home_goals < away_goals:

            away["wins"] += 1
            away["points"] += 3

            home["losses"] += 1

        else:

            home["draws"] += 1
            away["draws"] += 1

            home["points"] += 1
            away["points"] += 1

    for stats in standings.values():

        games = stats["games"]

        stats["goal_difference"] = (
            stats["goals_scored"]
            - stats["goals_conceded"]
        )

        stats["points_per_game"] = (
            stats["points"] / games
            if games > 0
            else None
        )

        stats["points_percentage"] = (
            stats["points"] / (games * 3)
            if games > 0
            else None
        )

        stats["avg_goals_scored"] = (
            stats["goals_scored"] / games
            if games > 0
            else None
        )

        stats["avg_goals_conceded"] = (
            stats["goals_conceded"] / games
            if games > 0
            else None
        )

    table = pd.DataFrame(
        standings.values()
    )

    table = table.sort_values(
        [
            "points",
            "goal_difference",
            "goals_scored",
            "team",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    # Equipes empatadas nos critérios utilizados
    # recebem a mesma posição.
    positions = []

    previous_key = None
    current_position = 0

    for index, row in table.iterrows():

        key = (
            row["points"],
            row["goal_difference"],
            row["goals_scored"],
        )

        if key != previous_key:

            current_position = index + 1
            previous_key = key

        positions.append(current_position)

    table.insert(
        0,
        "position",
        positions,
    )

    return table


def get_team_standings(
    table,
    team,
):
    """
    Retorna os dados de uma equipe
    na classificação calculada.
    """

    row = table.loc[
        table["team"] == team
    ]

    if row.empty:
        raise ValueError(
            f"Equipe não encontrada: {team}"
        )

    stats = row.iloc[0].to_dict()

    stats.pop("team")

    return stats


def calculate_standings_features(
    matches,
    season,
    home_team,
    away_team,
    before_date,
):
    """
    Gera características da classificação
    para as duas equipes analisadas.
    """

    if home_team == away_team:
        raise ValueError(
            "As equipes devem ser diferentes."
        )

    table = calculate_standings(
        matches,
        season,
        before_date,
    )

    home_stats = get_team_standings(
        table,
        home_team,
    )

    away_stats = get_team_standings(
        table,
        away_team,
    )

    features = {}

    for name, value in home_stats.items():

        features[
            f"home_standings_{name}"
        ] = value

    for name, value in away_stats.items():

        features[
            f"away_standings_{name}"
        ] = value

    features["standings_position_advantage"] = (
        away_stats["position"]
        - home_stats["position"]
    )

    features["standings_points_difference"] = (
        home_stats["points"]
        - away_stats["points"]
    )

    features["standings_goal_difference_gap"] = (
        home_stats["goal_difference"]
        - away_stats["goal_difference"]
    )

    home_ppg = home_stats["points_per_game"]
    away_ppg = away_stats["points_per_game"]

    features["standings_ppg_difference"] = (
        home_ppg - away_ppg
        if pd.notna(home_ppg)
        and pd.notna(away_ppg)
        else None
    )

    return features
