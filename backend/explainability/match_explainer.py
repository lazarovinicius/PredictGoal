import numpy as np
import pandas as pd

from backend.explainability.feature_mapper import (
    build_feature_mapping,
)

from backend.explainability.shap_engine import (
    calculate_shap_values,
    validate_input,
)

from backend.explainability.feature_grouping import (
    group_shap_values,
)


CLASS_LABELS_PT = {
    0: "Vitória do visitante",
    1: "Empate",
    2: "Vitória do mandante",
}


CONTRIBUTION_THRESHOLD = 1e-10


def get_contribution_direction(value):

    if value > CONTRIBUTION_THRESHOLD:

        return "positive"

    if value < -CONTRIBUTION_THRESHOLD:

        return "negative"

    return "neutral"


def get_feature_value(row, name):

    value = row[name]

    if pd.isna(value):

        return None

    return float(value)


def extract_feature_contributions(
    row,
    result,
    match_index,
    class_index,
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

    contributions = []

    for i, name in enumerate(feature_names):

        information = mapping[name]

        original_name = information[
            "original_name"
        ]

        original_value = get_feature_value(
            row,
            original_name,
        )

        transformed_value = float(
            result["transformed_values"][
                match_index, i
            ]
        )

        contribution = float(
            result["shap_values"][
                match_index, i, class_index
            ]
        )

        is_indicator = information[
            "is_missing_indicator"
        ]

        is_missing = original_value is None

        contributions.append({
            **information,

            "original_value": original_value,

            "transformed_value": transformed_value,

            "is_missing": is_missing,

            "is_imputed": (
                is_missing and not is_indicator
            ),

            "contribution": contribution,

            "contribution_pp": (
                contribution * 100
            ),

            "absolute_contribution": (
                abs(contribution)
            ),

            "direction": (
                get_contribution_direction(
                    contribution
                )
            ),
        })

    contributions.sort(
        key=lambda item: (
            item["absolute_contribution"]
        ),
        reverse=True,
    )

    return contributions


def select_top_factors(
    contributions,
    top_n=5,
):

    if (
        isinstance(top_n, bool)
        or not isinstance(top_n, int)
        or top_n < 1
    ):

        raise ValueError(
            "top_n deve ser um inteiro positivo."
        )

    positive = [
        item for item in contributions
        if item["direction"] == "positive"
    ]

    negative = [
        item for item in contributions
        if item["direction"] == "negative"
    ]

    positive.sort(
        key=lambda item: item["contribution"],
        reverse=True,
    )

    negative.sort(
        key=lambda item: item["contribution"],
    )

    return {
        "positive_factors": positive[:top_n],
        "negative_factors": negative[:top_n],
    }

def extract_category_contributions(
    grouped,
    match_index,
    class_index,
):

    categories = []

    for i, details in enumerate(
        grouped["category_details"]
    ):

        contribution = float(
            grouped["grouped_values"][
                match_index, i, class_index
            ]
        )

        original = float(
            grouped["original_values"][
                match_index, i, class_index
            ]
        )

        missing = float(
            grouped["missing_values"][
                match_index, i, class_index
            ]
        )

        categories.append({
            **details,

            "contribution": contribution,

            "contribution_pp": contribution * 100,

            "original_contribution_pp": original * 100,

            "missing_indicator_contribution_pp": (
                missing * 100
            ),

            "direction": get_contribution_direction(
                contribution
            ),
        })

    categories.sort(
        key=lambda item: abs(
            item["contribution"]
        ),
        reverse=True,
    )

    return categories


def explain_class(
    row,
    result,
    grouped,
    match_index,
    class_index,
    top_n=5,
    model_type="scientific",
):

    class_id = result["classes"][class_index]

    contributions = extract_feature_contributions(
        row,
        result,
        match_index,
        class_index,
        model_type=model_type,
    )

    factors = select_top_factors(
        contributions,
        top_n=top_n,
    )

    categories = extract_category_contributions(
        grouped,
        match_index,
        class_index,
    )

    probability = float(
        result["probabilities"][
            match_index, class_index
        ]
    )

    base = float(
        result["base_values"][
            match_index, class_index
        ]
    )

    total = sum(
        item["contribution"]
        for item in contributions
    )

    reconstructed = base + total

    if not np.isclose(
        reconstructed,
        probability,
        atol=1e-6,
        rtol=0,
    ):

        raise ValueError(
            "Falha na aditividade individual."
        )

    return {
        "class_id": class_id,

        "class_name": result["class_names"][
            class_index
        ],

        "label": CLASS_LABELS_PT[class_id],

        "probability": probability,

        "probability_percentage": probability * 100,

        "base_probability": base,

        "base_probability_percentage": base * 100,

        "total_contribution": total,

        "total_contribution_pp": total * 100,

        "reconstructed_probability": reconstructed,

        "positive_factors": factors[
            "positive_factors"
        ],

        "negative_factors": factors[
            "negative_factors"
        ],

        "categories": categories,

        "all_contributions": contributions,

        "additivity_valid": True,
    }


def explain_match(
    X,
    top_n=5,
    model_type="scientific",
):

    X = validate_input(
        X,
        model_type=model_type,
    )

    if len(X) != 1:

        raise ValueError(
            "Informe exatamente uma partida."
        )

    result = calculate_shap_values(
        X,
        model_type=model_type,
    )

    grouped = group_shap_values(
        result,
        model_type=model_type,
    )

    row = X.iloc[0]

    explanations = {}

    for class_index, class_name in enumerate(
        result["class_names"]
    ):

        explanations[class_name] = explain_class(
            row,
            result,
            grouped,
            match_index=0,
            class_index=class_index,
            top_n=top_n,
            model_type=model_type,
        )

    probabilities = result["probabilities"][0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = result["class_names"][
        predicted_index
    ]

    predicted_probability = float(
        probabilities[predicted_index]
    )

    missing_count = int(
        row.isna().sum()
    )

    return {
        "predicted_class": predicted_class,

        "predicted_label": explanations[
            predicted_class
        ]["label"],

        "predicted_probability": (
            predicted_probability
        ),

        "predicted_probability_percentage": (
            predicted_probability * 100
        ),

        "probabilities": {
            name: float(probabilities[i])
            for i, name in enumerate(
                result["class_names"]
            )
        },

        "explanations": explanations,

        "data_quality": {
            "original_features": len(row),

            "missing_features": missing_count,

            "available_features": (
                len(row) - missing_count
            ),

            "completeness_percentage": (
                (len(row) - missing_count)
                / len(row) * 100
            ),
        },

        "additivity_valid": True,

        "max_additivity_error": max(
            result["max_additivity_error"],
            grouped["max_additivity_error"],
        ),
    }