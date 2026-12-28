import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import gammaln

from backend.experiments.v2.dixon_coles import (
    calculate_match_probabilities,
)


def fit_dixon_coles(
    matches,
    before_date,
    decay=0.0019,
    regularization=0.01,
):

    cutoff = pd.Timestamp(before_date)

    history = matches.copy()

    history["date"] = pd.to_datetime(
        history["date"]
    )

    history = history[
        history["date"] < cutoff
    ].dropna(
        subset=["home_goals", "away_goals"]
    ).copy()

    if history.empty:
        raise ValueError("Historico insuficiente.")

    teams = sorted(
        set(history["home_team"])
        | set(history["away_team"])
    )

    n = len(teams)

    team_index = {
        team: index
        for index, team in enumerate(teams)
    }

    home = history["home_team"].map(
        team_index
    ).to_numpy(dtype=int)

    away = history["away_team"].map(
        team_index
    ).to_numpy(dtype=int)

    x = history["home_goals"].to_numpy(dtype=float)
    y = history["away_goals"].to_numpy(dtype=float)

    days = (
        cutoff - history["date"]
    ).dt.days.to_numpy()

    weights = np.exp(-decay * days)

    def unpack(params):

        attack = params[:n]
        attack = attack - attack.mean()

        defense = params[n:2*n]

        advantage = params[-2]
        rho = params[-1]

        return attack, defense, advantage, rho

    def objective(params):

        attack, defense, advantage, rho = unpack(
            params
        )

        home_expected = np.exp(
            attack[home]
            + defense[away]
            + advantage
        )

        away_expected = np.exp(
            attack[away]
            + defense[home]
        )

        tau = np.ones(len(history))

        mask = (x == 0) & (y == 0)

        tau[mask] = (
            1 - home_expected[mask]
            * away_expected[mask] * rho
        )

        mask = (x == 0) & (y == 1)

        tau[mask] = (
            1 + home_expected[mask] * rho
        )

        mask = (x == 1) & (y == 0)

        tau[mask] = (
            1 + away_expected[mask] * rho
        )

        mask = (x == 1) & (y == 1)

        tau[mask] = 1 - rho

        if np.any(tau <= 0):
            return 1e10

        log_likelihood = (
            x * np.log(home_expected)
            - home_expected
            - gammaln(x + 1)
            + y * np.log(away_expected)
            - away_expected
            - gammaln(y + 1)
            + np.log(tau)
        )

        penalty = regularization * (
            np.sum(attack ** 2)
            + np.sum(defense ** 2)
        )

        return (
            -np.sum(weights * log_likelihood)
            + penalty
        )

    initial = np.zeros(2*n + 2)

    initial[-2] = 0.20
    initial[-1] = 0.0

    bounds = (
        [(-1.5, 1.5)] * (2*n)
        + [(-0.5, 0.8), (-0.3, 0.3)]
    )

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 500,
            "maxfun": 100000,
            "ftol": 1e-10,
        },
    )

    if not result.success:
        raise RuntimeError(
            f"Falha na otimizacao: {result.message}"
        )

    attack, defense, advantage, rho = unpack(
        result.x
    )

    return {
        "teams": teams,
        "attack": dict(zip(teams, attack)),
        "defense": dict(zip(teams, defense)),
        "home_advantage": float(advantage),
        "rho": float(rho),
        "decay": float(decay),
        "matches": len(history),
        "before_date": str(cutoff.date()),
        "converged": bool(result.success),
        "objective": float(result.fun),
    }


def predict_dixon_coles(
    model,
    home_team,
    away_team,
):

    attack = model["attack"]
    defense = model["defense"]

    home_expected = np.exp(
        attack.get(home_team, 0.0)
        + defense.get(
            away_team,
            np.mean(list(defense.values())),
        )
        + model["home_advantage"]
    )

    away_expected = np.exp(
        attack.get(away_team, 0.0)
        + defense.get(
            home_team,
            np.mean(list(defense.values())),
        )
    )

    probabilities = calculate_match_probabilities(
        home_expected,
        away_expected,
        model["rho"],
    )

    return {
        "home_expected_goals": float(home_expected),
        "away_expected_goals": float(away_expected),
        "away_probability": float(probabilities[0]),
        "draw_probability": float(probabilities[1]),
        "home_probability": float(probabilities[2]),
    }