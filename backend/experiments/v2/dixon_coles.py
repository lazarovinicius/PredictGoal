import numpy as np

from scipy.stats import poisson


def tau_correction(
    home_goals,
    away_goals,
    home_expected,
    away_expected,
    rho,
):

    if home_goals == 0 and away_goals == 0:
        return 1 - home_expected * away_expected * rho

    if home_goals == 0 and away_goals == 1:
        return 1 + home_expected * rho

    if home_goals == 1 and away_goals == 0:
        return 1 + away_expected * rho

    if home_goals == 1 and away_goals == 1:
        return 1 - rho

    return 1.0


def calculate_score_matrix(
    home_expected,
    away_expected,
    rho=0.0,
    max_goals=20,
):

    parameters = np.asarray(
        [home_expected, away_expected, rho],
        dtype=float,
    )

    if not np.isfinite(parameters).all():
        raise ValueError("Parametros invalidos.")

    if home_expected <= 0 or away_expected <= 0:
        raise ValueError("Expectativas devem ser positivas.")

    if max_goals < 1:
        raise ValueError("Limite de gols invalido.")

    required_home = int(
        poisson.ppf(1 - 1e-10, home_expected)
    )

    required_away = int(
        poisson.ppf(1 - 1e-10, away_expected)
    )

    max_goals = max(
        max_goals,
        required_home,
        required_away,
    )

    goals = np.arange(max_goals + 1)

    home_distribution = poisson.pmf(
        goals, home_expected
    )

    away_distribution = poisson.pmf(
        goals, away_expected
    )

    matrix = np.outer(
        home_distribution,
        away_distribution,
    )

    if matrix.sum() < 1 - 1e-8:
        raise ValueError("Limite de gols insuficiente.")

    for home_goals in range(2):

        for away_goals in range(2):

            correction = tau_correction(
                home_goals,
                away_goals,
                home_expected,
                away_expected,
                rho,
            )

            if correction <= 0:
                raise ValueError(
                    "Correcao Dixon-Coles invalida."
                )

            matrix[home_goals, away_goals] *= correction

    total = matrix.sum()

    if not np.isfinite(total) or total <= 0:
        raise ValueError("Matriz invalida.")

    return matrix / total


def calculate_match_probabilities(
    home_expected,
    away_expected,
    rho=0.0,
):

    matrix = calculate_score_matrix(
        home_expected,
        away_expected,
        rho,
    )

    home_win = np.tril(matrix, k=-1).sum()
    draw = np.trace(matrix)
    away_win = np.triu(matrix, k=1).sum()

    return np.asarray(
        [away_win, draw, home_win],
        dtype=float,
    )


def calculate_most_likely_score(
    home_expected,
    away_expected,
    rho=0.0,
):

    matrix = calculate_score_matrix(
        home_expected,
        away_expected,
        rho,
    )

    home_goals, away_goals = np.unravel_index(
        np.argmax(matrix),
        matrix.shape,
    )

    return {
        "home_goals": int(home_goals),
        "away_goals": int(away_goals),
        "probability": float(
            matrix[home_goals, away_goals]
        ),
    }