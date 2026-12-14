import numpy as np
import pandas as pd


def get_completed_history(matches, before_date):
    cutoff = pd.Timestamp(before_date).normalize()

    dates = pd.to_datetime(matches["date"])

    history = matches[
        (dates.dt.normalize() < cutoff)
        & matches["home_goals"].notna()
        & matches["away_goals"].notna()
    ].copy()

    return history.sort_values(
        ["date", "match_id"],
        ascending=False,
    )


def calculate_league_averages(
    history,
    window=380,
):
    recent = history.head(window)

    if recent.empty:
        return {
            "home_goals": np.nan,
            "away_goals": np.nan,
            "games": 0,
        }

    return {
        "home_goals": float(
            recent["home_goals"].mean()
        ),
        "away_goals": float(
            recent["away_goals"].mean()
        ),
        "games": len(recent),
    }


def calculate_venue_strength(
    history,
    team,
    venue,
    league_averages,
    window=20,
    prior_games=5,
):
    if venue == "home":
        team_history = history[
            history["home_team"] == team
        ].head(window)

        scored_column = "home_goals"
        conceded_column = "away_goals"

        league_scored = league_averages["home_goals"]
        league_conceded = league_averages["away_goals"]

    elif venue == "away":
        team_history = history[
            history["away_team"] == team
        ].head(window)

        scored_column = "away_goals"
        conceded_column = "home_goals"

        league_scored = league_averages["away_goals"]
        league_conceded = league_averages["home_goals"]

    else:
        raise ValueError("Local invalido.")

    games = len(team_history)

    result = {
        "games": games,
        "attack_strength": np.nan,
        "defensive_weakness": np.nan,
        "adjusted_goals_scored": np.nan,
        "adjusted_goals_conceded": np.nan,
    }

    if (
        not np.isfinite(league_scored)
        or not np.isfinite(league_conceded)
        or league_scored <= 0
        or league_conceded <= 0
    ):
        return result

    scored = (
        team_history[scored_column].sum()
        + prior_games * league_scored
    ) / (games + prior_games)

    conceded = (
        team_history[conceded_column].sum()
        + prior_games * league_conceded
    ) / (games + prior_games)

    result.update({
        "attack_strength":
            float(scored / league_scored),

        "defensive_weakness":
            float(conceded / league_conceded),

        "adjusted_goals_scored":
            float(scored),

        "adjusted_goals_conceded":
            float(conceded),
    })

    return result


def calculate_strength_features(
    matches,
    home_team,
    away_team,
    before_date,
):
    history = get_completed_history(
        matches,
        before_date,
    )

    league = calculate_league_averages(history)

    home = calculate_venue_strength(
        history,
        home_team,
        "home",
        league,
    )

    away = calculate_venue_strength(
        history,
        away_team,
        "away",
        league,
    )

    features = {
        "strength_league_home_goals":
            league["home_goals"],

        "strength_league_away_goals":
            league["away_goals"],

        "strength_league_games":
            league["games"],
    }

    for side, values in [
        ("home", home),
        ("away", away),
    ]:
        for name, value in values.items():
            features[
                f"{side}_strength_{name}"
            ] = value

    features["strength_attack_difference"] = (
        home["attack_strength"]
        - away["attack_strength"]
    )

    features["strength_defense_advantage"] = (
        away["defensive_weakness"]
        - home["defensive_weakness"]
    )

    features["strength_expected_home_goals"] = (
        league["home_goals"]
        * home["attack_strength"]
        * away["defensive_weakness"]
    )

    features["strength_expected_away_goals"] = (
        league["away_goals"]
        * away["attack_strength"]
        * home["defensive_weakness"]
    )

    return features