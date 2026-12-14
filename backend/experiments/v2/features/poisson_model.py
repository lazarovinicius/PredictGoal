import numpy as np

from scipy.stats import poisson

from backend.experiments.v2.features.team_strength import (
    calculate_strength_features,
)


def calculate_poisson_probabilities(
    home_expected,
    away_expected,
    max_goals=20,
):
    if max_goals < 3:
        raise ValueError("Limite de gols invalido.")

    result = {
        "home_win": np.nan,
        "draw": np.nan,
        "away_win": np.nan,
        "both_teams_score": np.nan,
        "over_2_5": np.nan,
        "under_2_5": np.nan,
        "home_clean_sheet": np.nan,
        "away_clean_sheet": np.nan,
        "expected_total_goals": np.nan,
        "expected_goal_difference": np.nan,
        "score_0_0": np.nan,
        "score_1_0": np.nan,
        "score_0_1": np.nan,
        "score_1_1": np.nan,
        "score_2_1": np.nan,
        "score_1_2": np.nan,
        "score_2_2": np.nan,
    }

    if (
        not np.isfinite(home_expected)
        or not np.isfinite(away_expected)
    ):
        return result

    if home_expected < 0 or away_expected < 0:
        raise ValueError("Gols esperados negativos.")

    goals = np.arange(max_goals + 1)

    home_distribution = poisson.pmf(
        goals,
        home_expected,
    )

    away_distribution = poisson.pmf(
        goals,
        away_expected,
    )

    matrix = np.outer(
        home_distribution,
        away_distribution,
    )

    total_probability = matrix.sum()

    if total_probability < 1 - 1e-8:
        raise ValueError(
            "Limite de gols insuficiente."
        )

    matrix = matrix / total_probability

    home_win = np.tril(matrix, k=-1).sum()
    draw = np.trace(matrix)
    away_win = np.triu(matrix, k=1).sum()

    home_grid, away_grid = np.meshgrid(
        goals,
        goals,
        indexing="ij",
    )

    total_goals = home_grid + away_grid

    both_score = matrix[
        (home_grid > 0) & (away_grid > 0)
    ].sum()

    over_2_5 = matrix[
        total_goals >= 3
    ].sum()

    under_2_5 = matrix[
        total_goals <= 2
    ].sum()

    result.update({
        "home_win": float(home_win),
        "draw": float(draw),
        "away_win": float(away_win),

        "both_teams_score": float(both_score),

        "over_2_5": float(over_2_5),
        "under_2_5": float(under_2_5),

        "home_clean_sheet":
            float(matrix[:, 0].sum()),

        "away_clean_sheet":
            float(matrix[0, :].sum()),

        "expected_total_goals":
            float(home_expected + away_expected),

        "expected_goal_difference":
            float(home_expected - away_expected),

        "score_0_0": float(matrix[0, 0]),
        "score_1_0": float(matrix[1, 0]),
        "score_0_1": float(matrix[0, 1]),
        "score_1_1": float(matrix[1, 1]),
        "score_2_1": float(matrix[2, 1]),
        "score_1_2": float(matrix[1, 2]),
        "score_2_2": float(matrix[2, 2]),
    })

    return result


def calculate_poisson_features(
    matches,
    home_team,
    away_team,
    before_date,
):
    strength = calculate_strength_features(
        matches,
        home_team,
        away_team,
        before_date,
    )

    probabilities = calculate_poisson_probabilities(
        strength["strength_expected_home_goals"],
        strength["strength_expected_away_goals"],
    )

    return {
        f"poisson_{name}": value
        for name, value in probabilities.items()
    }