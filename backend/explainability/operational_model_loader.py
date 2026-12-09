import joblib
import numpy as np

from functools import lru_cache

from backend.ml.config import MODELS_DIR

from backend.ml.freeze_model import (
    calculate_sha256,
)


OPERATIONAL_MODEL_PATH = (
    MODELS_DIR / "random_forest_operational.joblib"
)

EXPECTED_OPERATIONAL_HASH = (
    "fa2e1033b0afdb9ba8d4b81e05c43f2a4"
    "25b84d17a9695a353c20f588fee6d44"
)

EXPECTED_MODEL_NAME = "random_forest_operational"

EXPECTED_MODEL_VERSION = "1.0.0"

EXPECTED_ORIGINAL_FEATURES = 245

EXPECTED_TRANSFORMED_FEATURES = 359

EXPECTED_MISSING_INDICATORS = 114

EXPECTED_CLASSES = [0, 1, 2]

EXPECTED_TRAIN_MATCHES = 3800

EXPECTED_TREES = 300

def validate_operational_model_integrity():
    """Verifica a integridade do modelo operacional."""

    if not OPERATIONAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo operacional nao encontrado: "
            f"{OPERATIONAL_MODEL_PATH}"
        )

    current_hash = calculate_sha256(
        OPERATIONAL_MODEL_PATH
    )

    if current_hash != EXPECTED_OPERATIONAL_HASH:
        raise ValueError(
            "A integridade do modelo operacional "
            "foi violada."
        )

    return current_hash

@lru_cache(maxsize=1)
def load_operational_model():
    """Carrega e valida o modelo operacional."""

    validate_operational_model_integrity()

    artifact = joblib.load(
        OPERATIONAL_MODEL_PATH
    )

    expected_metadata = {
        "model_name": EXPECTED_MODEL_NAME,
        "model_version": EXPECTED_MODEL_VERSION,
        "purpose": "operational",
        "league": "Premier League",
        "train_matches": EXPECTED_TRAIN_MATCHES,
        "original_features": EXPECTED_ORIGINAL_FEATURES,
        "transformed_features": EXPECTED_TRANSFORMED_FEATURES,
        "missing_indicators": EXPECTED_MISSING_INDICATORS,
        "classes": EXPECTED_CLASSES,
        "calibration": "original",
        "independent_test_evaluated": False,
        "provisional_data_used": False,
    }

    for key, expected in expected_metadata.items():

        if artifact.get(key) != expected:
            raise ValueError(
                f"Metadado operacional invalido: {key}"
            )

    pipeline = artifact["pipeline"]

    model = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    original_names = artifact["feature_columns"]

    transformed_names = list(
        preprocessor.get_feature_names_out(
            original_names
        )
    )

    if len(original_names) != EXPECTED_ORIGINAL_FEATURES:
        raise ValueError(
            "Quantidade original de features invalida."
        )

    if len(set(original_names)) != len(original_names):
        raise ValueError(
            "Features originais duplicadas."
        )

    if len(transformed_names) != EXPECTED_TRANSFORMED_FEATURES:
        raise ValueError(
            "Quantidade transformada invalida."
        )

    if transformed_names != artifact[
        "transformed_feature_names"
    ]:
        raise ValueError(
            "Ordem das features transformadas invalida."
        )

    if model.n_features_in_ != len(transformed_names):
        raise ValueError(
            "Dimensoes do modelo invalidas."
        )

    if not np.array_equal(
        model.classes_,
        EXPECTED_CLASSES,
    ):
        raise ValueError(
            "Classes operacionais invalidas."
        )

    if len(model.estimators_) != EXPECTED_TREES:
        raise ValueError(
            "Quantidade de arvores invalida."
        )

    return artifact

def get_operational_pipeline():

    return load_operational_model()["pipeline"]


def get_operational_random_forest():

    return get_operational_pipeline().named_steps[
        "model"
    ]


def get_operational_preprocessor():

    return get_operational_pipeline().named_steps[
        "preprocessor"
    ]


def get_operational_original_feature_names():

    return list(
        load_operational_model()["feature_columns"]
    )


def get_operational_transformed_feature_names():

    return list(
        get_operational_preprocessor()
        .get_feature_names_out(
            get_operational_original_feature_names()
        )
    )