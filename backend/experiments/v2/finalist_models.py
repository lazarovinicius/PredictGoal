import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits

from backend.experiments.v2.config import N_JOBS

from backend.experiments.v2.finalist_config import (
    FINALISTS,
    BASELINE,
)

from backend.experiments.v2.candidate_models import (
    create_pipeline,
)

from backend.experiments.v2.alternative_models import (
    create_alternative_model,
)

from backend.experiments.v2.hierarchical_service import (
    train_hierarchical_models,
    predict_hierarchical_probabilities,
)

from backend.experiments.v2.run_benchmark import (
    predict_probabilities,
)


def train_ml_finalist(name, X_train, y_train):

    targets = np.asarray(y_train, dtype=int)

    if len(X_train) != len(targets):
        raise ValueError("Dimensoes incompatíveis.")

    if set(targets) != {0, 1, 2}:
        raise ValueError("Classes de treinamento invalidas.")

    if name == BASELINE["name"]:

        model = DummyClassifier(
            strategy=BASELINE["strategy"]
        )

        model.fit(X_train, targets)

        return model

    configuration = FINALISTS[name]

    architecture = configuration["architecture"]

    if architecture == "hierarchical":

        return train_hierarchical_models(
            configuration["candidate"],
            X_train,
            targets,
        )

    if architecture == "random_forest":

        model = create_pipeline(
            RandomForestClassifier(
                **configuration["parameters"]
            )
        )

    elif architecture == "alternative":

        model = create_alternative_model(
            configuration
        )

    else:

        raise ValueError(
            f"Arquitetura ML invalida: {architecture}"
        )

    with threadpool_limits(limits=N_JOBS):

        model.fit(X_train, targets)

    return model

def predict_ml_finalist(name, model, X):

    if name == BASELINE["name"]:

        probabilities = predict_probabilities(
            model,
            X,
        )

    elif FINALISTS[name]["architecture"] == "hierarchical":

        probabilities = predict_hierarchical_probabilities(
            model,
            X,
        )

    else:

        with threadpool_limits(limits=N_JOBS):

            probabilities = predict_probabilities(
                model,
                X,
            )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if probabilities.shape != (len(X), 3):
        raise ValueError("Dimensoes invalidas.")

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

    return probabilities

def combine_hybrid_predictions(
    rf_probabilities,
    dc_probabilities,
):

    configuration = FINALISTS["hybrid_rf_dc"]

    rf = np.asarray(
        rf_probabilities,
        dtype=float,
    )

    dc = np.asarray(
        dc_probabilities,
        dtype=float,
    )

    if rf.shape != dc.shape:
        raise ValueError("Dimensoes divergentes.")

    if rf.ndim != 2 or rf.shape[1] != 3:
        raise ValueError("Formato invalido.")

    for probabilities in (rf, dc):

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

    rf_weight = configuration["rf_weight"]
    dc_weight = configuration["dc_weight"]

    if not np.isclose(rf_weight + dc_weight, 1.0):
        raise ValueError("Pesos invalidos.")

    if min(rf_weight, dc_weight) < 0:
        raise ValueError("Pesos negativos.")

    combined = (
        rf * rf_weight
        + dc * dc_weight
    )

    return combined / combined.sum(
        axis=1,
        keepdims=True,
    )