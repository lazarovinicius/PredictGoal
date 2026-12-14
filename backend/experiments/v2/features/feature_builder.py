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

from backend.experiments.v2.features.performance_trends import (
    calculate_trend_features,
)

from backend.experiments.v2.features.opponent_strength import (
    calculate_opponent_features,
)

from backend.experiments.v2.features.match_balance import (
    calculate_balance_features,
)


EXPECTED_NEW_FEATURES = 243

FEATURE_GROUPS = {
    "weighted_form": 60,
    "team_strength": 17,
    "poisson": 17,
    "performance_trends": 48,
    "opponent_strength": 72,
    "match_balance": 29,
}


def build_advanced_features(
    matches,
    elo_history,
    home_team,
    away_team,
    before_date,
    ratings=None,
):
    weighted = calculate_weighted_match_features(
        matches,
        home_team,
        away_team,
        before_date,
    )

    strength = calculate_strength_features(
        matches,
        home_team,
        away_team,
        before_date,
    )

    poisson = calculate_poisson_probabilities(
        strength["strength_expected_home_goals"],
        strength["strength_expected_away_goals"],
    )

    poisson_features = {
        f"poisson_{name}": value
        for name, value in poisson.items()
    }

    trends = calculate_trend_features(
        matches,
        home_team,
        away_team,
        before_date,
    )

    opponents = calculate_opponent_features(
        elo_history,
        home_team,
        away_team,
        before_date,
    )

    balance = calculate_balance_features(
        matches,
        home_team,
        away_team,
        before_date,
        weighted=weighted,
        strength=strength,
        poisson=poisson,
        ratings=ratings,
    )

    groups = {
        "weighted_form": weighted,
        "team_strength": strength,
        "poisson": poisson_features,
        "performance_trends": trends,
        "opponent_strength": opponents,
        "match_balance": balance,
    }

    features = {}

    for group_name, group_features in groups.items():

        expected = FEATURE_GROUPS[group_name]

        if len(group_features) != expected:
            raise ValueError(
                f"Quantidade invalida: {group_name}"
            )

        duplicated = (
            set(features)
            & set(group_features)
        )

        if duplicated:
            raise ValueError(
                f"Features duplicadas: {duplicated}"
            )

        features.update(group_features)

    if len(features) != EXPECTED_NEW_FEATURES:
        raise ValueError(
            "Total de features incorreto."
        )

    values = np.asarray(
        list(features.values()),
        dtype=float,
    )

    if np.isinf(values).any():
        raise ValueError(
            "Valores infinitos encontrados."
        )

    return features