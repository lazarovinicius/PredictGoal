from functools import lru_cache

import numpy as np
import pandas as pd

from backend.services.match_feature_service import (
    load_match_catalog,
    find_match,
    get_pre_match_history,
)

from backend.experiments.v2_optimizer_revision.dixon_coles_training import (
    fit_dixon_coles,
    predict_dixon_coles,
)


MODEL_NAME = "dixon_coles"
MODEL_VERSION = "2.0.1"

DECAY = 0.0019
REGULARIZATION = 0.01


@lru_cache(maxsize=8)
def load_model(before_date):

    matches = load_match_catalog()

    history = get_pre_match_history(
        matches,
        before_date,
    )

    if history.empty:
        raise ValueError(
            "Historico insuficiente para previsao."
        )

    model = fit_dixon_coles(
        history,
        before_date,
        decay=DECAY,
        regularization=REGULARIZATION,
    )

    return model


def probabilidades_dixon_coles(partida_id):

    matches = load_match_catalog()

    match = find_match(
        matches,
        partida_id,
    )

    before_date = pd.Timestamp(
        match.date
    ).normalize()

    model = load_model(
        before_date.strftime("%Y-%m-%d")
    )

    result = predict_dixon_coles(
        model,
        match.home_team,
        match.away_team,
    )

    probabilities = {
        "vitoria_mandante": float(
            result["home_probability"]
        ),
        "empate": float(
            result["draw_probability"]
        ),
        "vitoria_visitante": float(
            result["away_probability"]
        ),
    }

    values = np.array(
        list(probabilities.values())
    )

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.isclose(
            values.sum(), 1.0,
            atol=1e-6,
            rtol=0,
        )
    ):
        raise ValueError(
            "Probabilidades invalidas."
        )

    return probabilities


def comparar_modelos(partida_id):

    from backend.services.probability_service import (
        probabilidades,
    )

    return {
        "partida_id": partida_id,

        "random_forest": {
            "versao": "1.0.0",
            "probabilidades": probabilidades(
                partida_id
            ),
        },

        "dixon_coles": {
            "versao": MODEL_VERSION,
            "probabilidades": (
                probabilidades_dixon_coles(
                    partida_id
                )
            ),
        },
    }