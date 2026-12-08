import joblib
import numpy as np

from functools import lru_cache

from backend.ml.config import MODEL_PATH

from backend.ml.freeze_model import (
    calculate_sha256,
)


EXPECTED_MODEL_HASH = (
    "171be370567c6a0d727ad657efa96d069"
    "c7cbabeb99895e93f9df920969d4d69"
)

EXPECTED_MODEL_VERSION = "1.0.0"

EXPECTED_MODEL_NAME = "random_forest_optimized"

EXPECTED_ORIGINAL_FEATURES = 245

EXPECTED_TRANSFORMED_FEATURES = 359

EXPECTED_CLASSES = [0, 1, 2]


def validate_model_integrity():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Modelo nao encontrado: {MODEL_PATH}"
        )

    current_hash = calculate_sha256(
        MODEL_PATH
    )

    if current_hash != EXPECTED_MODEL_HASH:

        raise ValueError(
            "A integridade do modelo foi violada."
        )

    return current_hash


@lru_cache(maxsize=1)
def load_model():

    validate_model_integrity()

    artifact = joblib.load(MODEL_PATH)

    if artifact["model_version"] != (
        EXPECTED_MODEL_VERSION
    ):

        raise ValueError(
            "Versao do modelo invalida."
        )

    if artifact["model_name"] != (
        EXPECTED_MODEL_NAME
    ):

        raise ValueError(
            "Tipo de modelo invalido."
        )

    pipeline = artifact["pipeline"]

    model = pipeline.named_steps["model"]

    feature_columns = artifact[
        "feature_columns"
    ]

    if len(feature_columns) != (
        EXPECTED_ORIGINAL_FEATURES
    ):

        raise ValueError(
            "Quantidade de features invalida."
        )

    if model.n_features_in_ != (
        EXPECTED_TRANSFORMED_FEATURES
    ):

        raise ValueError(
            "Features transformadas invalidas."
        )

    if not np.array_equal(
        model.classes_,
        EXPECTED_CLASSES,
    ):

        raise ValueError(
            "Classes do modelo invalidas."
        )

    return artifact


def get_pipeline():

    return load_model()["pipeline"]


def get_random_forest():

    return get_pipeline().named_steps[
        "model"
    ]


def get_preprocessor():

    return get_pipeline().named_steps[
        "preprocessor"
    ]


def get_original_feature_names():

    return list(
        load_model()["feature_columns"]
    )


def get_transformed_feature_names():

    names = get_preprocessor().get_feature_names_out(
        get_original_feature_names()
    )

    if len(names) != (
        EXPECTED_TRANSFORMED_FEATURES
    ):

        raise ValueError(
            "Nomes das features inconsistentes."
        )

    return list(names)


def get_model_information():

    artifact = load_model()

    model = get_random_forest()

    return {
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
        "scenario": artifact["scenario"],
        "classes": model.classes_.tolist(),
        "trees": len(model.estimators_),
        "original_features": len(
            get_original_feature_names()
        ),
        "transformed_features": len(
            get_transformed_feature_names()
        ),
        "sha256": validate_model_integrity(),
    }


def main():

    information = get_model_information()

    print("=" * 60)

    print("PREDICTGOAL - MODEL LOADER")

    print("=" * 60)

    for key, value in information.items():

        print(f"{key}: {value}")

    print("=" * 60)

    print("Modelo carregado com sucesso.")

    print("Integridade verificada.")


if __name__ == "__main__":

    main()