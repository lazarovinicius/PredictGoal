import numpy as np

from threadpoolctl import threadpool_limits

from backend.experiments.v2.config import N_JOBS

from backend.experiments.v2.hierarchical_models import (
    create_hierarchical_models,
)


def train_hierarchical_models(candidate, X_train, y_train):

    targets = np.asarray(y_train, dtype=int)

    if set(targets) != {0, 1, 2}:
        raise ValueError("Classes de treinamento invalidas.")

    if len(X_train) != len(targets):
        raise ValueError("Dimensoes incompatíveis.")

    models = create_hierarchical_models(candidate)

    # Classificador 1: empate ou nao empate.
    draw_targets = (targets == 1).astype(int)

    # Classificador 2: mandante ou visitante.
    non_draw_mask = targets != 1

    winner_targets = (
        targets[non_draw_mask] == 2
    ).astype(int)

    with threadpool_limits(limits=N_JOBS):

        models["draw_model"].fit(
            X_train,
            draw_targets,
        )

        models["winner_model"].fit(
            X_train.iloc[non_draw_mask],
            winner_targets,
        )

    return models


def positive_probability(model, X):

    classes = np.asarray(model.classes_)

    if set(classes) != {0, 1}:
        raise ValueError("Classes binarias invalidas.")

    positive_index = np.where(classes == 1)[0][0]

    probabilities = model.predict_proba(X)

    return probabilities[:, positive_index]


def combine_hierarchical_probabilities(
    draw_probability,
    home_given_non_draw,
):

    draw_probability = np.asarray(
        draw_probability, dtype=float
    )

    home_given_non_draw = np.asarray(
        home_given_non_draw, dtype=float
    )

    if draw_probability.shape != home_given_non_draw.shape:
        raise ValueError("Dimensoes incompatíveis.")

    if draw_probability.ndim != 1:
        raise ValueError("Formato de probabilidades invalido.")

    for values in (
        draw_probability,
        home_given_non_draw,
    ):

        if not np.isfinite(values).all():
            raise ValueError("Probabilidades nao finitas.")

        if ((values < 0) | (values > 1)).any():
            raise ValueError("Probabilidades invalidas.")

    non_draw_probability = 1.0 - draw_probability

    home_probability = (
        non_draw_probability * home_given_non_draw
    )

    away_probability = (
        non_draw_probability
        * (1.0 - home_given_non_draw)
    )

    probabilities = np.column_stack([
        away_probability,
        draw_probability,
        home_probability,
    ])

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("Soma de probabilidades invalida.")

    return probabilities


def predict_hierarchical_probabilities(models, X):

    with threadpool_limits(limits=N_JOBS):

        draw_probability = positive_probability(
            models["draw_model"],
            X,
        )

        home_given_non_draw = positive_probability(
            models["winner_model"],
            X,
        )

    return combine_hierarchical_probabilities(
        draw_probability,
        home_given_non_draw,
    )