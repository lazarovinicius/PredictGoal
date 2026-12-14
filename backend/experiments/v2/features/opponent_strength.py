import numpy as np
import pandas as pd

from backend.features.elo_rating import (
    expected_score,
    update_ratings,
)


def build_elo_history(matches):
    history = matches[
        matches["home_goals"].notna()
        & matches["away_goals"].notna()
    ].copy()

    history["date"] = pd.to_datetime(
        history["date"]
    ).dt.normalize()

    history = history.sort_values(
        ["date", "match_id"]
    )

    ratings = {}
    records = []

    for date, daily in history.groupby(
        "date", sort=True
    ):
        snapshot = ratings.copy()

        for match in daily.itertuples(index=False):

            home_elo = snapshot.get(
                match.home_team, 1500.0
            )

            away_elo = snapshot.get(
                match.away_team, 1500.0
            )

            home_expected = expected_score(
                home_elo,
                away_elo,
            )

            difference = (
                match.home_goals
                - match.away_goals
            )

            home_score = (
                1.0 if difference > 0
                else 0.5 if difference == 0
                else 0.0
            )

            records.append({
                "match_id": match.match_id,
                "date": date,
                "team": match.home_team,
                "opponent": match.away_team,
                "team_elo": home_elo,
                "opponent_elo": away_elo,
                "expected_score": home_expected,
                "actual_score": home_score,
                "goal_difference": difference,
            })

            records.append({
                "match_id": match.match_id,
                "date": date,
                "team": match.away_team,
                "opponent": match.home_team,
                "team_elo": away_elo,
                "opponent_elo": home_elo,
                "expected_score": 1 - home_expected,
                "actual_score": 1 - home_score,
                "goal_difference": -difference,
            })

        for match in daily.itertuples(index=False):

            home_elo = ratings.get(
                match.home_team, 1500.0
            )

            away_elo = ratings.get(
                match.away_team, 1500.0
            )

            new_home, new_away = update_ratings(
                home_elo,
                away_elo,
                match.home_goals,
                match.away_goals,
            )

            ratings[match.home_team] = new_home
            ratings[match.away_team] = new_away

    return pd.DataFrame(records)

def calculate_opponent_form(
    elo_history,
    team,
    before_date,
    window=10,
):
    cutoff = pd.Timestamp(
        before_date
    ).normalize()

    history = elo_history[
        (elo_history["team"] == team)
        & (elo_history["date"] < cutoff)
    ].sort_values(
        ["date", "match_id"],
        ascending=False,
    ).head(window)

    result = {
        "opponent_elo_mean": np.nan,
        "opponent_elo_std": np.nan,
        "elo_difference_mean": np.nan,
        "expected_score_mean": np.nan,
        "actual_score_mean": np.nan,
        "performance_above_expected": np.nan,
        "strong_opponents_rate": np.nan,
        "weak_opponents_rate": np.nan,
        "score_against_strong": np.nan,
        "score_against_weak": np.nan,
        "goal_difference_against_strong": np.nan,
        "goal_difference_against_weak": np.nan,
    }

    if history.empty:
        return result

    elo_difference = (
        history["team_elo"]
        - history["opponent_elo"]
    )

    strong = history[
        elo_difference <= -50
    ]

    weak = history[
        elo_difference >= 50
    ]

    result.update({
        "opponent_elo_mean":
            history["opponent_elo"].mean(),

        "opponent_elo_std":
            history["opponent_elo"].std(ddof=0),

        "elo_difference_mean":
            elo_difference.mean(),

        "expected_score_mean":
            history["expected_score"].mean(),

        "actual_score_mean":
            history["actual_score"].mean(),

        "performance_above_expected":
            (
                history["actual_score"]
                - history["expected_score"]
            ).mean(),

        "strong_opponents_rate":
            len(strong) / len(history),

        "weak_opponents_rate":
            len(weak) / len(history),

        "score_against_strong":
            strong["actual_score"].mean(),

        "score_against_weak":
            weak["actual_score"].mean(),

        "goal_difference_against_strong":
            strong["goal_difference"].mean(),

        "goal_difference_against_weak":
            weak["goal_difference"].mean(),
    })

    return {
        name: float(value)
        for name, value in result.items()
    }


def calculate_opponent_features(
    elo_history,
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

            form = calculate_opponent_form(
                elo_history,
                team,
                before_date,
                window=window,
            )

            for name, value in form.items():
                features[
                    f"{side}_opponent_{window}_{name}"
                ] = value

    return features