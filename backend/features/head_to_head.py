import pandas as pd

from backend.features.team_form import (
    calculate_team_form,
)


def get_head_to_head_history(
    matches,
    home_team,
    away_team,
    before_date,
    same_venue=False,
):
    """
    Retorna confrontos anteriores entre duas equipes.
    """

    if home_team == away_team:
        raise ValueError(
            "As equipes devem ser diferentes."
        )

    before_date = pd.Timestamp(before_date)

    dates = pd.to_datetime(matches["date"])

    direct = (
        (matches["home_team"] == home_team)
        & (matches["away_team"] == away_team)
    )

    reverse = (
        (matches["home_team"] == away_team)
        & (matches["away_team"] == home_team)
    )

    if same_venue:
        mask = direct
    else:
        mask = direct | reverse

    history = matches.loc[
        (dates < before_date) & mask
    ].copy()

    history["date"] = pd.to_datetime(
        history["date"]
    )

    history = history.sort_values(
        ["date", "match_id"],
        ascending=False,
    )

    return history


def calculate_head_to_head(
    matches,
    home_team,
    away_team,
    before_date,
    window=5,
    same_venue=False,
):
    """
    Calcula estatisticas dos ultimos confrontos.
    """

    if window <= 0:
        raise ValueError(
            "A janela deve ser maior que zero."
        )

    history = get_head_to_head_history(
        matches,
        home_team,
        away_team,
        before_date,
        same_venue,
    ).head(window)

    home_stats = calculate_team_form(
        history,
        home_team,
        before_date,
        window,
    )

    away_stats = calculate_team_form(
        history,
        away_team,
        before_date,
        window,
    )

    games = len(history)

    stats = {
        "games": games,

        "home_wins": home_stats["wins"],
        "away_wins": away_stats["wins"],
        "draws": home_stats["draws"],

        "home_goals": home_stats["goals_scored"],
        "away_goals": away_stats["goals_scored"],

        "home_avg_goals": (
            home_stats["avg_goals_scored"]
        ),

        "away_avg_goals": (
            away_stats["avg_goals_scored"]
        ),

        "home_win_rate": home_stats["win_rate"],
        "away_win_rate": away_stats["win_rate"],
        "draw_rate": home_stats["draw_rate"],

        "home_points": home_stats["points"],
        "away_points": away_stats["points"],

        "home_points_percentage": (
            home_stats["points_percentage"]
        ),

        "away_points_percentage": (
            away_stats["points_percentage"]
        ),

        "home_clean_sheets": (
            home_stats["clean_sheets"]
        ),

        "away_clean_sheets": (
            away_stats["clean_sheets"]
        ),

        "avg_total_goals": None,
        "both_teams_scored": 0,
        "both_teams_scored_rate": None,
        "over_2_5": 0,
        "over_2_5_rate": None,

        "days_since_last_meeting": (
            home_stats["days_since_last_match"]
        ),
    }

    if games == 0:
        return stats

    total_goals = (
        history["home_goals"]
        + history["away_goals"]
    )

    both_scored = (
        (history["home_goals"] > 0)
        & (history["away_goals"] > 0)
    )

    over_2_5 = total_goals > 2.5

    stats["avg_total_goals"] = float(
        total_goals.mean()
    )

    stats["both_teams_scored"] = int(
        both_scored.sum()
    )

    stats["both_teams_scored_rate"] = float(
        both_scored.mean()
    )

    stats["over_2_5"] = int(
        over_2_5.sum()
    )

    stats["over_2_5_rate"] = float(
        over_2_5.mean()
    )

    return stats


def calculate_h2h_features(
    matches,
    home_team,
    away_team,
    before_date,
    windows=(5, 10),
):
    """
    Consolida as caracteristicas de confrontos
    diretos em diferentes janelas.
    """

    features = {}

    for window in windows:

        stats = calculate_head_to_head(
            matches,
            home_team,
            away_team,
            before_date,
            window,
        )

        for name, value in stats.items():

            features[
                f"h2h_last_{window}_{name}"
            ] = value

    venue_stats = calculate_head_to_head(
        matches,
        home_team,
        away_team,
        before_date,
        window=5,
        same_venue=True,
    )

    for name, value in venue_stats.items():

        features[
            f"h2h_same_venue_last_5_{name}"
        ] = value

    return features
