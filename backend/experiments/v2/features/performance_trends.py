import numpy as np

from backend.experiments.v2.features.team_strength import (
    get_completed_history,
)


def calculate_slope(values):
    values = np.asarray(values, dtype=float)

    if len(values) < 3:
        return np.nan

    x = np.arange(len(values), dtype=float)

    slope = np.polyfit(x, values, 1)[0]

    return float(slope)


def calculate_team_trends(
    history,
    team,
    window=10,
):
    team_history = history[
        (history["home_team"] == team)
        | (history["away_team"] == team)
    ].head(window)

    team_history = team_history.sort_values(
        ["date", "match_id"]
    )

    result = {
        "goals_scored_std": np.nan,
        "goals_conceded_std": np.nan,
        "goal_difference_std": np.nan,
        "points_std": np.nan,
        "goals_scored_trend": np.nan,
        "goals_conceded_trend": np.nan,
        "goal_difference_trend": np.nan,
        "points_trend": np.nan,
    }

    if len(team_history) < 2:
        return result

    is_home = team_history["home_team"] == team

    scored = np.where(
        is_home,
        team_history["home_goals"],
        team_history["away_goals"],
    ).astype(float)

    conceded = np.where(
        is_home,
        team_history["away_goals"],
        team_history["home_goals"],
    ).astype(float)

    difference = scored - conceded

    points = np.where(
        difference > 0,
        3,
        np.where(difference == 0, 1, 0),
    ).astype(float)

    result.update({
        "goals_scored_std":
            float(np.std(scored)),

        "goals_conceded_std":
            float(np.std(conceded)),

        "goal_difference_std":
            float(np.std(difference)),

        "points_std":
            float(np.std(points)),

        "goals_scored_trend":
            calculate_slope(scored),

        "goals_conceded_trend":
            calculate_slope(conceded),

        "goal_difference_trend":
            calculate_slope(difference),

        "points_trend":
            calculate_slope(points),
    })

    return result


def calculate_trend_features(
    matches,
    home_team,
    away_team,
    before_date,
):
    history = get_completed_history(
        matches,
        before_date,
    )

    features = {}

    for side, team in [
        ("home", home_team),
        ("away", away_team),
    ]:
        for window in (5, 10, 20):

            trends = calculate_team_trends(
                history,
                team,
                window=window,
            )

            for name, value in trends.items():
                features[
                    f"{side}_trend_{window}_{name}"
                ] = value

    return features