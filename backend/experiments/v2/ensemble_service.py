import numpy as np
import pandas as pd

from backend.experiments.v2.config import (
    REPORTS_DIR,
    CV_VALIDATION_SEASONS,
)


NORMAL_MODELS = (
    "rf_v2_013",
    "rf_v2_007",
    "rf_v2_027",
)

BALANCED_MODELS = (
    "rf_v2_004",
    "rf_v2_010",
    "rf_v2_016",
)

SELECTED_MODELS = NORMAL_MODELS + BALANCED_MODELS

PROBABILITY_COLUMNS = [
    "away_probability",
    "draw_probability",
    "home_probability",
]


def load_ensemble_predictions():

    path = (
        REPORTS_DIR
        / "hyperparameter_search_predictions.csv"
    )

    dataset = pd.read_csv(path)

    dataset = dataset[
        dataset["configuration"].isin(SELECTED_MODELS)
    ].copy()

    if len(dataset) != 9120:
        raise ValueError("Quantidade incorreta de previsoes.")

    if dataset.isna().any().any():
        raise ValueError("Valores ausentes encontrados.")

    if dataset.duplicated(
        ["configuration", "match_id"]
    ).any():
        raise ValueError("Previsoes duplicadas.")

    if set(dataset["season"]) != set(
        CV_VALIDATION_SEASONS
    ):
        raise ValueError("Temporadas incorretas.")

    reference = None
    probabilities = {}

    for model in SELECTED_MODELS:

        rows = dataset[
            dataset["configuration"] == model
        ].sort_values(
            ["season", "match_id"]
        ).reset_index(drop=True)

        if len(rows) != 1520:
            raise ValueError(
                f"Previsoes incompletas: {model}"
            )

        metadata = rows[
            ["season", "match_id", "target"]
        ].copy()

        if reference is None:
            reference = metadata

        elif not reference.equals(metadata):
            raise ValueError(
                f"Partidas desalinhadas: {model}"
            )

        values = rows[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Probabilidades invalidas.")

        if ((values < 0) | (values > 1)).any():
            raise ValueError("Probabilidades fora do limite.")

        if not np.allclose(
            values.sum(axis=1),
            1,
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("Somas invalidas.")

        probabilities[model] = values

    return reference, probabilities


def combine_probabilities(probabilities, weights):

    if not weights:
        raise ValueError("Nenhum peso informado.")

    if not set(weights).issubset(probabilities):
        raise ValueError("Modelo desconhecido.")

    values = np.asarray(
        list(weights.values()),
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError("Pesos invalidos.")

    if (values < 0).any():
        raise ValueError("Pesos negativos.")

    if not np.isclose(
        values.sum(), 1, atol=1e-8, rtol=0
    ):
        raise ValueError("Os pesos devem somar 1.")

    combined = sum(
        probabilities[model] * weight
        for model, weight in weights.items()
    )

    return combined / combined.sum(
        axis=1, keepdims=True
    )