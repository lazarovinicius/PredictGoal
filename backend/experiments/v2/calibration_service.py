import numpy as np

from scipy.optimize import minimize_scalar
from scipy.special import softmax

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss


EPSILON = 1e-12

CALIBRATION_METHODS = (
    "original",
    "temperature",
    "sigmoid",
    "isotonic",
)


def normalize_probabilities(probabilities):

    p = np.asarray(probabilities, dtype=float)

    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("Formato incorreto.")

    if not np.isfinite(p).all():
        raise ValueError("Probabilidades invalidas.")

    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilidades fora do limite.")

    p = np.clip(p, EPSILON, 1)

    return p / p.sum(axis=1, keepdims=True)


def apply_temperature(probabilities, temperature):

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperatura invalida.")

    p = normalize_probabilities(probabilities)

    return softmax(
        np.log(p) / temperature,
        axis=1,
    )


def fit_calibrator(probabilities, targets, method):

    p = normalize_probabilities(probabilities)
    y = np.asarray(targets)

    if len(p) != len(y):
        raise ValueError("Quantidades diferentes.")

    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Classes incorretas.")

    if method == "original":
        return {"method": method}

    if method == "temperature":

        def objective(temperature):

            calibrated = apply_temperature(
                p, temperature
            )

            return log_loss(
                y,
                calibrated,
                labels=[0, 1, 2],
            )

        result = minimize_scalar(
            objective,
            bounds=(0.25, 4.0),
            method="bounded",
        )

        if not result.success:
            raise ValueError("Falha na otimizacao.")

        return {
            "method": method,
            "temperature": float(result.x),
        }

    if method not in ("sigmoid", "isotonic"):
        raise ValueError("Metodo desconhecido.")

    models = []

    for class_id in range(3):

        binary_target = (y == class_id).astype(int)

        if method == "sigmoid":

            model = LogisticRegression(
                C=1.0,
                max_iter=2000,
            )

            values = np.log(
                p[:, class_id]
                / np.clip(
                    1 - p[:, class_id],
                    EPSILON,
                    1,
                )
            ).reshape(-1, 1)

            model.fit(values, binary_target)

        else:

            model = IsotonicRegression(
                out_of_bounds="clip",
                y_min=0,
                y_max=1,
            )

            model.fit(
                p[:, class_id],
                binary_target,
            )

        models.append(model)

    return {
        "method": method,
        "models": models,
    }


def apply_calibrator(probabilities, calibrator):

    p = normalize_probabilities(probabilities)

    method = calibrator["method"]

    if method == "original":
        return p

    if method == "temperature":

        return apply_temperature(
            p,
            calibrator["temperature"],
        )

    if method not in ("sigmoid", "isotonic"):
        raise ValueError("Metodo desconhecido.")

    calibrated = np.zeros_like(p)

    for class_id, model in enumerate(
        calibrator["models"]
    ):

        if method == "sigmoid":

            values = np.log(
                p[:, class_id]
                / np.clip(
                    1 - p[:, class_id],
                    EPSILON,
                    1,
                )
            ).reshape(-1, 1)

            calibrated[:, class_id] = (
                model.predict_proba(values)[:, 1]
            )

        else:

            calibrated[:, class_id] = model.predict(
                p[:, class_id]
            )

    return normalize_probabilities(calibrated)