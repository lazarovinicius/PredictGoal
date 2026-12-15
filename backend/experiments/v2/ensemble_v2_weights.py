import numpy as np

from scipy.optimize import minimize

from sklearn.metrics import log_loss

from backend.experiments.v2.ensemble_service import (
    combine_probabilities,
)


WEIGHT_STRATEGIES = {
    "optimized_free": {
        "regularization": 0.0,
        "max_weight": 1.0,
    },

    "optimized_regularized_001": {
        "regularization": 0.01,
        "max_weight": 1.0,
    },

    "optimized_regularized_005": {
        "regularization": 0.05,
        "max_weight": 1.0,
    },

    "optimized_limited": {
        "regularization": 0.0,
        "max_weight": 0.50,
    },
}


def create_equal_weights(candidates):

    candidates = tuple(candidates)

    if not candidates:
        raise ValueError("Nenhum candidato informado.")

    weight = 1.0 / len(candidates)

    return {
        candidate: weight
        for candidate in candidates
    }


def optimize_weights(
    probabilities,
    targets,
    regularization=0.0,
    max_weight=1.0,
):

    candidates = tuple(probabilities)

    count = len(candidates)

    if count == 0:
        raise ValueError("Nenhum candidato informado.")

    if not 0 < max_weight <= 1:
        raise ValueError("Limite de peso invalido.")

    if count * max_weight < 1:
        raise ValueError("Limite de peso inviavel.")

    if regularization < 0:
        raise ValueError("Regularizacao invalida.")

    targets = np.asarray(targets, dtype=int)

    if len(targets) == 0:
        raise ValueError("Targets vazios.")

    matrix = np.stack(
        [probabilities[name] for name in candidates],
        axis=0,
    )

    if matrix.shape != (count, len(targets), 3):
        raise ValueError("Dimensoes invalidas.")

    initial = np.full(
        count,
        1.0 / count,
    )

    def objective(weights):

        combined = np.tensordot(
            weights,
            matrix,
            axes=(0, 0),
        )

        combined = combined / combined.sum(
            axis=1,
            keepdims=True,
        )

        loss = log_loss(
            targets,
            combined,
            labels=[0, 1, 2],
        )

        penalty = regularization * np.sum(
            (weights - initial) ** 2
        )

        return float(loss + penalty)

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[
            (0.0, max_weight)
            for _ in candidates
        ],
        constraints=[
            {
                "type": "eq",
                "fun": lambda weights: weights.sum() - 1,
            }
        ],
        options={
            "maxiter": 500,
            "ftol": 1e-10,
        },
    )

    if not result.success:
        raise RuntimeError(
            f"Falha na otimizacao: {result.message}"
        )

    values = np.clip(
        result.x,
        0.0,
        max_weight,
    )

    values = values / values.sum()

    if (values > max_weight + 1e-8).any():
        raise ValueError("Limite de peso ultrapassado.")

    weights = {
        candidate: float(value)
        for candidate, value in zip(
            candidates,
            values,
        )
    }

    combine_probabilities(
        probabilities,
        weights,
    )

    return weights