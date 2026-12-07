import numpy as np

from scipy.optimize import minimize_scalar
from scipy.special import softmax

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.utils.validation import check_is_fitted

from backend.ml.config import CLASS_ORDER
from backend.ml.metrics import validate_probabilities


EPSILON = 1e-12

CALIBRATION_METHODS = (
    "original",
    "sigmoid",
    "isotonic",
    "temperature",
)


# ==========================================================
# FUNCOES AUXILIARES
# ==========================================================

def normalize_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilidades nao finitas."
        )

    probabilities = np.clip(
        probabilities,
        EPSILON,
        1.0,
    )

    probabilities = (
        probabilities
        / probabilities.sum(
            axis=1,
            keepdims=True,
        )
    )

    return validate_probabilities(
        probabilities
    )


def probability_logits(probabilities):

    probabilities = np.clip(
        probabilities,
        EPSILON,
        1.0 - EPSILON,
    )

    return (
        np.log(probabilities)
        - np.log1p(-probabilities)
    )


def apply_temperature(
    probabilities,
    temperature,
):

    if (
        not np.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(
            "Temperatura deve ser positiva."
        )

    probabilities = validate_probabilities(
        probabilities
    )

    logits = np.log(
        np.clip(
            probabilities,
            EPSILON,
            1.0,
        )
    )

    calibrated = softmax(
        logits / temperature,
        axis=1,
    )

    return validate_probabilities(
        calibrated
    )


# ==========================================================
# CALIBRADOR MULTICLASSE
# ==========================================================

class ProbabilityCalibrator(BaseEstimator):

    def __init__(
        self,
        method="original",
    ):

        self.method = method

    def fit(
        self,
        probabilities,
        y,
    ):

        if self.method not in CALIBRATION_METHODS:

            raise ValueError(
                f"Metodo invalido: {self.method}"
            )

        probabilities = validate_probabilities(
            probabilities
        )

        y = np.asarray(y)

        if y.ndim != 1:

            raise ValueError(
                "Target deve ser unidimensional."
            )

        if len(probabilities) != len(y):

            raise ValueError(
                "Quantidade de amostras inconsistente."
            )

        if set(np.unique(y)) != set(CLASS_ORDER):

            raise ValueError(
                "Todas as classes sao necessarias."
            )

        self.classes_ = np.asarray(
            CLASS_ORDER
        )

        self.calibrators_ = []

        self.temperature_ = 1.0

        self.n_samples_ = len(y)

        # --------------------------------------------------
        # PROBABILIDADES ORIGINAIS
        # --------------------------------------------------

        if self.method == "original":

            pass

        # --------------------------------------------------
        # CALIBRACAO SIGMOIDE
        # --------------------------------------------------

        elif self.method == "sigmoid":

            logits = probability_logits(
                probabilities
            )

            for index, label in enumerate(
                self.classes_
            ):

                binary_target = (
                    y == label
                ).astype(int)

                calibrator = LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    random_state=42,
                )

                calibrator.fit(
                    logits[:, index].reshape(-1, 1),
                    binary_target,
                )

                self.calibrators_.append(
                    calibrator
                )

        # --------------------------------------------------
        # CALIBRACAO ISOTONICA
        # --------------------------------------------------

        elif self.method == "isotonic":

            for index, label in enumerate(
                self.classes_
            ):

                binary_target = (
                    y == label
                ).astype(int)

                calibrator = IsotonicRegression(
                    y_min=0.0,
                    y_max=1.0,
                    increasing=True,
                    out_of_bounds="clip",
                )

                calibrator.fit(
                    probabilities[:, index],
                    binary_target,
                )

                self.calibrators_.append(
                    calibrator
                )

        # --------------------------------------------------
        # TEMPERATURE SCALING
        # --------------------------------------------------

        elif self.method == "temperature":

            def objective(log_temperature):

                temperature = float(
                    np.exp(log_temperature)
                )

                calibrated = apply_temperature(
                    probabilities,
                    temperature,
                )

                return log_loss(
                    y,
                    calibrated,
                    labels=CLASS_ORDER,
                )

            optimization = minimize_scalar(
                objective,
                bounds=(
                    np.log(0.1),
                    np.log(10.0),
                ),
                method="bounded",
                options={
                    "xatol": 1e-6,
                },
            )

            if not optimization.success:

                raise RuntimeError(
                    "Falha na otimizacao da temperatura."
                )

            self.temperature_ = float(
                np.exp(optimization.x)
            )

        self.is_fitted_ = True

        return self

    def transform(
        self,
        probabilities,
    ):

        check_is_fitted(
            self,
            "is_fitted_",
        )

        probabilities = validate_probabilities(
            probabilities
        )

        if self.method == "original":

            return probabilities.copy()

        if self.method == "temperature":

            return apply_temperature(
                probabilities,
                self.temperature_,
            )

        calibrated = np.zeros_like(
            probabilities,
            dtype=float,
        )

        if self.method == "sigmoid":

            logits = probability_logits(
                probabilities
            )

            for index, calibrator in enumerate(
                self.calibrators_
            ):

                calibrated[:, index] = (
                    calibrator.predict_proba(
                        logits[:, index].reshape(-1, 1)
                    )[:, 1]
                )

        elif self.method == "isotonic":

            for index, calibrator in enumerate(
                self.calibrators_
            ):

                calibrated[:, index] = (
                    calibrator.predict(
                        probabilities[:, index]
                    )
                )

        return normalize_probabilities(
            calibrated
        )

    def predict_proba(
        self,
        probabilities,
    ):

        return self.transform(
            probabilities
        )

    def predict(
        self,
        probabilities,
    ):

        calibrated = self.transform(
            probabilities
        )

        return self.classes_[
            calibrated.argmax(axis=1)
        ]


# ==========================================================
# DIAGNOSTICOS DE CALIBRACAO
# ==========================================================

def calculate_binary_calibration(
    y_true,
    probabilities,
    n_bins=10,
):

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if (
        y_true.ndim != 1
        or probabilities.ndim != 1
        or len(y_true) != len(probabilities)
        or len(y_true) == 0
    ):

        raise ValueError(
            "Dados de calibracao invalidos."
        )

    if not np.isin(y_true, [0, 1]).all():

        raise ValueError(
            "Resultados devem ser binarios."
        )

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilidades invalidas."
        )

    if (
        not isinstance(n_bins, int)
        or n_bins < 2
    ):

        raise ValueError(
            "Quantidade de faixas invalida."
        )

    edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    indexes = np.digitize(
        probabilities,
        edges[1:-1],
    )

    bins = []

    ece = 0.0

    mce = 0.0

    for index in range(n_bins):

        mask = indexes == index

        count = int(mask.sum())

        if count == 0:

            continue

        mean_probability = float(
            probabilities[mask].mean()
        )

        observed_frequency = float(
            y_true[mask].mean()
        )

        error = abs(
            mean_probability
            - observed_frequency
        )

        ece += (
            count / len(y_true)
        ) * error

        mce = max(
            mce,
            error,
        )

        bins.append({
            "bin": index,
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": count,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "absolute_error": float(error),
        })

    return {
        "ece": float(ece),
        "mce": float(mce),
        "mean_probability": float(
            probabilities.mean()
        ),
        "observed_frequency": float(
            y_true.mean()
        ),
        "bins": bins,
    }


def calculate_calibration_metrics(
    y_true,
    probabilities,
    n_bins=10,
):

    probabilities = validate_probabilities(
        probabilities
    )

    y_true = np.asarray(y_true)

    if (
        y_true.ndim != 1
        or len(y_true) != len(probabilities)
        or not np.isin(y_true, CLASS_ORDER).all()
    ):

        raise ValueError(
            "Targets invalidos."
        )

    class_names = {
        0: "away",
        1: "draw",
        2: "home",
    }

    per_class = {}

    for index, label in enumerate(
        CLASS_ORDER
    ):

        binary_target = (
            y_true == label
        ).astype(int)

        per_class[class_names[label]] = (
            calculate_binary_calibration(
                binary_target,
                probabilities[:, index],
                n_bins=n_bins,
            )
        )

    macro_ece = float(
        np.mean([
            result["ece"]
            for result in per_class.values()
        ])
    )

    macro_mce = float(
        np.mean([
            result["mce"]
            for result in per_class.values()
        ])
    )

    predicted_classes = np.asarray(
        CLASS_ORDER
    )[probabilities.argmax(axis=1)]

    confidence = probabilities.max(
        axis=1
    )

    correct = (
        predicted_classes == y_true
    ).astype(int)

    top_label = calculate_binary_calibration(
        correct,
        confidence,
        n_bins=n_bins,
    )

    return {
        "n_bins": n_bins,
        "macro_ece": macro_ece,
        "macro_mce": macro_mce,
        "top_label_ece": top_label["ece"],
        "top_label_mce": top_label["mce"],
        "per_class": per_class,
        "top_label": top_label,
    }
