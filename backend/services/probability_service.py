import numpy as np

from backend.services.match_feature_service import (
    generate_match_features,
)

from backend.explainability.operational_model_loader import (
    get_operational_pipeline,
    get_operational_original_feature_names,
)


def probabilidades(partida_id):

    match = generate_match_features(
        partida_id
    )

    feature_names = (
        get_operational_original_feature_names()
    )

    X = match[feature_names]

    pipeline = get_operational_pipeline()

    values = pipeline.predict_proba(X)[0]

    classes = pipeline.classes_

    if (
        not np.isfinite(values).all()
        or not np.isclose(values.sum(), 1.0)
        or (values < 0).any()
        or (values > 1).any()
    ):

        raise ValueError(
            "Probabilidades invalidas."
        )

    probabilities = dict(
        zip(classes, values)
    )

    return {
        "vitoria_mandante": float(probabilities[2]),
        "empate": float(probabilities[1]),
        "vitoria_visitante": float(probabilities[0]),
    }