import numpy as np

from backend.experiments.v2.features.weighted_form import (
    calculate_weighted_match_features,
)

from backend.experiments.v2.features.team_strength import (
    calculate_strength_features,
)

from backend.experiments.v2.features.poisson_model import (
    calculate_poisson_probabilities,
)

from backend.features.elo_rating import (
    calculate_elo_ratings,
)


def calculate_balance_features(
    matches,
    home_team,
    away_team,
    before_date,
    weighted=None,
    strength=None,
    poisson=None,
    ratings=None,
):
    if weighted is None:
        weighted = calculate_weighted_match_features(
            matches,
            home_team,
            away_team,
            before_date,
        )

    if strength is None:
        strength = calculate_strength_features(
            matches,
            home_team,
            away_team,
            before_date,
        )

    if poisson is None:
        poisson = calculate_poisson_probabilities(
            strength["strength_expected_home_goals"],
            strength["strength_expected_away_goals"],
        )

    if ratings is None:
        ratings = calculate_elo_ratings(
            matches,
            before_date,
        )

    home_elo = ratings.get(home_team, 1500.0)
    away_elo = ratings.get(away_team, 1500.0)

    elo_gap = abs(home_elo - away_elo)

    features = {
        "balance_elo_gap": elo_gap,

        "balance_adjusted_elo_gap":
            abs(home_elo + 60 - away_elo),

        "balance_elo_similarity":
            np.exp(-elo_gap / 400),

        "balance_attack_gap":
            abs(strength["strength_attack_difference"]),

        "balance_defense_gap":
            abs(strength["strength_defense_advantage"]),

        "balance_expected_goals_gap":
            abs(poisson["expected_goal_difference"]),

        "balance_win_probability_gap":
            abs(
                poisson["home_win"]
                - poisson["away_win"]
            ),

        "balance_draw_vs_best_win":
            poisson["draw"] - max(
                poisson["home_win"],
                poisson["away_win"],
            ),
    }

    for window in (5, 10, 20):

        home_prefix = f"home_weighted_{window}_"
        away_prefix = f"away_weighted_{window}_"

        for metric in (
            "weighted_points",
            "weighted_goals_scored",
            "weighted_goals_conceded",
            "weighted_goal_difference",
            "weighted_win_rate",
        ):
            home_value = weighted[
                home_prefix + metric
            ]

            away_value = weighted[
                away_prefix + metric
            ]

            features[
                f"balance_{window}_{metric}_gap"
            ] = abs(home_value - away_value)

        home_draw = weighted[
            home_prefix + "weighted_draw_rate"
        ]

        away_draw = weighted[
            away_prefix + "weighted_draw_rate"
        ]

        features[
            f"balance_{window}_average_draw_rate"
        ] = (home_draw + away_draw) / 2

        features[
            f"balance_{window}_draw_rate_gap"
        ] = abs(home_draw - away_draw)

    return {
        name: float(value)
        for name, value in features.items()
    }