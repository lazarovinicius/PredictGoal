import numpy as np
import pandas as pd


def calculate_weighted_form(
    matches,
    team,
    before_date,
    window=10,
    decay=0.8,
):
    if window <= 0:
        raise ValueError("Janela invalida.")

    if not 0 < decay <= 1:
        raise ValueError("Decaimento invalido.")

    cutoff = pd.Timestamp(before_date).normalize()

    dates = pd.to_datetime(matches["date"])

    history = matches[
        (dates.dt.normalize() < cutoff)
        & (
            (matches["home_team"] == team)
            | (matches["away_team"] == team)
        )
        & matches["home_goals"].notna()
        & matches["away_goals"].notna()
    ].copy()

    history = history.sort_values(
        ["date", "match_id"],
        ascending=False,
    ).head(window)

    result = {
        "games": len(history),
        "weighted_points": np.nan,
        "weighted_goals_scored": np.nan,
        "weighted_goals_conceded": np.nan,
        "weighted_goal_difference": np.nan,
        "weighted_win_rate": np.nan,
        "weighted_draw_rate": np.nan,
        "weighted_loss_rate": np.nan,
        "weighted_clean_sheet_rate": np.nan,
        "weighted_scoring_rate": np.nan,
    }

    if history.empty:
        return result

    is_home = history["home_team"] == team

    scored = np.where(
        is_home,
        history["home_goals"],
        history["away_goals"],
    ).astype(float)

    conceded = np.where(
        is_home,
        history["away_goals"],
        history["home_goals"],
    ).astype(float)

    wins = scored > conceded
    draws = scored == conceded
    losses = scored < conceded

    points = np.where(
        wins, 3, np.where(draws, 1, 0)
    )

    weights = decay ** np.arange(
        len(history),
        dtype=float,
    )

    weights = weights / weights.sum()

    def weighted_average(values):
        return float(
            np.sum(values * weights)
        )

    result.update({
        "weighted_points":
            weighted_average(points),

        "weighted_goals_scored":
            weighted_average(scored),

        "weighted_goals_conceded":
            weighted_average(conceded),

        "weighted_goal_difference":
            weighted_average(scored - conceded),

        "weighted_win_rate":
            weighted_average(wins),

        "weighted_draw_rate":
            weighted_average(draws),

        "weighted_loss_rate":
            weighted_average(losses),

        "weighted_clean_sheet_rate":
            weighted_average(conceded == 0),

        "weighted_scoring_rate":
            weighted_average(scored > 0),
    })

    return result


def calculate_weighted_match_features(
    matches,
    home_team,
    away_team,
    before_date,
):
    features = {}

    for side, team in [
        ("home", home_team),
        ("away", away_team),
    ]:
        for window in (5, 10, 20):

            form = calculate_weighted_form(
                matches,
                team,
                before_date,
                window=window,
            )

            for name, value in form.items():

                key = (
                    f"{side}_weighted_{window}_{name}"
                )

                features[key] = value

    return features