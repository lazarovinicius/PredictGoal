from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from backend.explainability.model_loader import (
    get_pipeline,
    get_random_forest,
    get_preprocessor,
    get_original_feature_names,
    get_transformed_feature_names,
)

from backend.explainability.operational_model_loader import (
    get_operational_pipeline,
    get_operational_random_forest,
    get_operational_preprocessor,
    get_operational_original_feature_names,
    get_operational_transformed_feature_names,
)

CLASS_NAMES = {
    0: "away_win",
    1: "draw",
    2: "home_win",
}

ADDITIVITY_TOLERANCE = 1e-6
def get_model_components(model_type="scientific"):
    """Seleciona os componentes do modelo solicitado."""

    if model_type == "scientific":

        return {
            "pipeline": get_pipeline(),
            "model": get_random_forest(),
            "preprocessor": get_preprocessor(),
            "original_names": get_original_feature_names(),
            "transformed_names": get_transformed_feature_names(),
        }

    if model_type == "operational":

        return {
            "pipeline": get_operational_pipeline(),
            "model": get_operational_random_forest(),
            "preprocessor": get_operational_preprocessor(),
            "original_names": get_operational_original_feature_names(),
            "transformed_names": get_operational_transformed_feature_names(),
        }

    raise ValueError(
        f"Tipo de modelo invalido: {model_type}"
    )


@lru_cache(maxsize=2)
def get_explainer(model_type="scientific"):

    components = get_model_components(
        model_type
    )

    model = components["model"]

    return shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )


def validate_input(X, model_type="scientific"):

    if not isinstance(X, pd.DataFrame):

        raise TypeError(
            "A entrada deve ser um DataFrame."
        )

    if X.empty:

        raise ValueError(
            "Nenhuma partida informada."
        )

    if X.columns.duplicated().any():

        raise ValueError(
            "Existem colunas duplicadas."
        )

    components = get_model_components(
        model_type
    )

    expected = components["original_names"]

    missing = [
        name for name in expected
        if name not in X.columns
    ]

    if missing:

        raise ValueError(
            f"Features ausentes: {missing}"
        )

    X = X[expected].copy()

    if not all(
        pd.api.types.is_numeric_dtype(X[col])
        for col in X.columns
    ):

        raise ValueError(
            "Todas as features devem ser numericas."
        )

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "A entrada possui valores infinitos."
        )

    return X


def transform_input(X, model_type="scientific"):

    X = validate_input(
        X,
        model_type=model_type,
    )

    components = get_model_components(
        model_type
    )

    transformed = components[
        "preprocessor"
    ].transform(X)

    transformed = np.asarray(
        transformed,
        dtype=float,
    )

    names = components["transformed_names"]

    if transformed.shape != (
        len(X), len(names)
    ):

        raise ValueError(
            "Dimensoes transformadas invalidas."
        )

    if not np.isfinite(transformed).all():

        raise ValueError(
            "Pre-processamento gerou valores invalidos."
        )

    return transformed


def calculate_shap_values(X, model_type="scientific"):

    components = get_model_components(
        model_type
    )

    X = validate_input(
        X,
        model_type=model_type,
    )

    transformed = transform_input(
        X,
        model_type=model_type,
    )

    explainer = get_explainer(
        model_type
    )

    explanation = explainer(transformed)

    values = np.asarray(
        explanation.values,
        dtype=float,
    )

    base_values = np.asarray(
        explanation.base_values,
        dtype=float,
    )

    probabilities = components[
        "pipeline"
    ].predict_proba(X)

    names = components["transformed_names"]

    classes = components["model"].classes_

    expected_shape = (
        len(X),
        len(names),
        len(classes),
    )

    if values.shape != expected_shape:

        raise ValueError(
            f"Dimensoes SHAP invalidas: {values.shape}"
        )

    if base_values.shape != probabilities.shape:

        raise ValueError(
            "Dimensoes dos valores base invalidas."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Contribuicoes SHAP invalidas."
        )

    if not np.isfinite(base_values).all():

        raise ValueError(
            "Valores base invalidos."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Probabilidades invalidas."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():

        raise ValueError(
            "Probabilidades fora do intervalo."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=ADDITIVITY_TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Probabilidades nao normalizadas."
        )

    reconstructed = (
        base_values
        + values.sum(axis=1)
    )

    max_error = float(
        np.max(
            np.abs(
                reconstructed - probabilities
            )
        )
    )

    if not np.allclose(
        reconstructed,
        probabilities,
        atol=ADDITIVITY_TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            f"Falha na aditividade: {max_error}"
        )

    return {
        "shap_values": values,
        "base_values": base_values,
        "probabilities": probabilities,
        "reconstructed": reconstructed,
        "transformed_values": transformed,
        "feature_names": names,
        "classes": classes.tolist(),
        "class_names": [
            CLASS_NAMES[int(c)]
            for c in classes
        ],
        "matches": len(X),
        "additivity_valid": True,
        "max_additivity_error": max_error,
    }


def main():

    from backend.ml.freeze_model import (
        prepare_final_split,
    )

    split = prepare_final_split()

    X = split["train"][
        get_original_feature_names()
    ].head(5)

    result = calculate_shap_values(X)

    print("=" * 60)
    print("PREDICTGOAL - SHAP ENGINE")
    print("=" * 60)

    print(
        "Partidas analisadas:",
        result["matches"],
    )

    print(
        "Dimensoes SHAP:",
        result["shap_values"].shape,
    )

    print(
        "Classes:",
        result["class_names"],
    )

    print(
        "Aditividade:",
        result["additivity_valid"],
    )

    print(
        "Erro maximo:",
        result["max_additivity_error"],
    )

    print("=" * 60)

    for i in range(result["matches"]):

        print(f"\nPartida {i + 1}")

        for j, name in enumerate(
            result["class_names"]
        ):

            probability = (
                result["probabilities"][i, j]
            )

            base = result["base_values"][i, j]

            contribution = (
                result["shap_values"][i, :, j].sum()
            )

            print(
                f"{name}: "
                f"base={base * 100:.2f}% | "
                f"contribuicao={contribution * 100:+.2f} p.p. | "
                f"probabilidade={probability * 100:.2f}%"
            )

    print("\nMotor SHAP executado com sucesso.")


if __name__ == "__main__":

    main()