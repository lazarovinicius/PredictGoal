import numpy as np

from backend.explainability.feature_mapper import (
    CATEGORY_NAMES,
    build_feature_mapping,
)

from backend.explainability.shap_engine import (
    calculate_shap_values,
    ADDITIVITY_TOLERANCE,
)


def group_shap_values(
    result,
    model_type="scientific",
):

    mapping = build_feature_mapping(
        model_type=model_type
    )

    feature_names = result["feature_names"]

    if feature_names != list(mapping):

        raise ValueError(
            "Ordem das features inconsistente."
        )

    values = np.asarray(
        result["shap_values"],
        dtype=float,
    )

    base_values = np.asarray(
        result["base_values"],
        dtype=float,
    )

    probabilities = np.asarray(
        result["probabilities"],
        dtype=float,
    )

    expected_shape = (
        result["matches"],
        len(feature_names),
        len(result["classes"]),
    )

    if values.shape != expected_shape:

        raise ValueError(
            "Dimensoes SHAP invalidas."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Valores SHAP invalidos."
        )

    if base_values.shape != probabilities.shape:

        raise ValueError(
            "Dimensoes das probabilidades invalidas."
        )

    if probabilities.shape != (
        result["matches"],
        len(result["classes"]),
    ):

        raise ValueError(
            "Quantidade de probabilidades invalida."
        )

    categories = list(CATEGORY_NAMES)

    grouped_values = np.zeros(
        (
            result["matches"],
            len(categories),
            len(result["classes"]),
        ),
        dtype=float,
    )

    original_values = np.zeros_like(
        grouped_values
    )

    missing_values = np.zeros_like(
        grouped_values
    )

    category_details = []

    for group_index, category in enumerate(
        categories
    ):

        indices = [
            i for i, name in enumerate(feature_names)
            if mapping[name]["category"] == category
        ]

        original_indices = [
            i for i in indices
            if not mapping[
                feature_names[i]
            ]["is_missing_indicator"]
        ]

        missing_indices = [
            i for i in indices
            if mapping[
                feature_names[i]
            ]["is_missing_indicator"]
        ]

        grouped_values[:, group_index, :] = (
            values[:, indices, :].sum(axis=1)
        )

        original_values[:, group_index, :] = (
            values[:, original_indices, :].sum(axis=1)
        )

        missing_values[:, group_index, :] = (
            values[:, missing_indices, :].sum(axis=1)
        )

        category_details.append({
            "category": category,
            "label": CATEGORY_NAMES[category],
            "original_features": len(
                original_indices
            ),
            "missing_indicators": len(
                missing_indices
            ),
            "total_features": len(indices),
        })

    if not np.allclose(
        grouped_values,
        original_values + missing_values,
        atol=ADDITIVITY_TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Falha na decomposicao das categorias."
        )

    if not np.allclose(
        grouped_values.sum(axis=1),
        values.sum(axis=1),
        atol=ADDITIVITY_TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Agrupamento alterou as contribuicoes."
        )

    reconstructed = (
        base_values
        + grouped_values.sum(axis=1)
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
            "Falha na aditividade agrupada."
        )

    return {
        "grouped_values": grouped_values,
        "original_values": original_values,
        "missing_values": missing_values,
        "base_values": base_values,
        "probabilities": probabilities,
        "reconstructed": reconstructed,
        "categories": categories,
        "category_details": category_details,
        "classes": result["classes"],
        "class_names": result["class_names"],
        "matches": result["matches"],
        "additivity_valid": True,
        "max_additivity_error": max_error,
    }


def calculate_grouped_shap(
    X,
    model_type="scientific",
):

    result = calculate_shap_values(
        X,
        model_type=model_type,
    )

    return group_shap_values(
        result,
        model_type=model_type,
    )