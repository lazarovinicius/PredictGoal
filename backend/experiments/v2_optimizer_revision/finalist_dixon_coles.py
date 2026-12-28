import numpy as np
import pandas as pd

from backend.experiments.v2.finalist_config import (
    FINALISTS,
)

from backend.experiments.v2_optimizer_revision.dixon_coles_training import (
    fit_dixon_coles,
    predict_dixon_coles,
)


def predict_dynamic_dixon_coles(matches, evaluation):

    configuration = FINALISTS[
        "dc_dynamic_0.0019_14d"
    ]

    decay = configuration["decay"]
    refit_days = configuration["refit_days"]
    regularization = configuration["regularization"]

    matches = matches.copy()
    evaluation = evaluation.copy()

    matches["date"] = pd.to_datetime(
        matches["date"]
    ).dt.normalize()

    evaluation["date"] = pd.to_datetime(
        evaluation["date"]
    ).dt.normalize()

    if evaluation.empty:
        raise ValueError("Avaliacao vazia.")

    if evaluation["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    evaluation["_position"] = np.arange(
        len(evaluation)
    )

    evaluation = evaluation.sort_values(
        ["date", "match_id"]
    )

    probabilities = np.empty(
        (len(evaluation), 3),
        dtype=float,
    )

    model = None
    last_update = None
    refits = 0
    cutoffs = [None] * len(evaluation)

    for date, daily in evaluation.groupby(
        "date", sort=True
    ):

        if (
            model is None
            or (date - last_update).days >= refit_days
        ):

            history = matches.loc[
                matches["date"] < date
            ]

            model = fit_dixon_coles(
                history,
                date,
                decay=decay,
                regularization=regularization,
            )

            last_update = date
            refits += 1

        for _, match in daily.iterrows():

            prediction = predict_dixon_coles(
                model,
                match["home_team"],
                match["away_team"],
            )

            position = int(match["_position"])

            probabilities[position] = [
                prediction["away_probability"],
                prediction["draw_probability"],
                prediction["home_probability"],
            ]

            cutoffs[position] = last_update.strftime(
                "%Y-%m-%d"
            )

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilidades nao finitas.")

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilidades invalidas.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Probabilidades nao normalizadas.")

    return probabilities, cutoffs, refits