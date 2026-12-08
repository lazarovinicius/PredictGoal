import json

import pandas as pd

from backend.explainability.model_loader import (
    get_original_feature_names,
    get_model_information,
)

from backend.explainability.explanation_generator import (
    generate_match_analysis,
)


SCHEMA_VERSION = "1.0.0"


REQUIRED_METADATA = [
    "match_id",
    "season",
    "date",
    "home_team",
    "away_team",
]


def validate_match_data(match_data):

    if not isinstance(match_data, pd.DataFrame):

        raise TypeError(
            "Os dados devem ser um DataFrame."
        )

    if len(match_data) != 1:

        raise ValueError(
            "Informe exatamente uma partida."
        )

    if match_data.columns.duplicated().any():

        raise ValueError(
            "Existem colunas duplicadas."
        )

    required_columns = (
        REQUIRED_METADATA
        + get_original_feature_names()
    )

    missing_columns = [
        column for column in required_columns
        if column not in match_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Colunas ausentes: {missing_columns}"
        )

    row = match_data.iloc[0]

    for column in REQUIRED_METADATA:

        if pd.isna(row[column]):

            raise ValueError(
                f"Metadado ausente: {column}"
            )

    for column in [
        "match_id",
        "season",
        "home_team",
        "away_team",
    ]:

        if (
            not isinstance(row[column], str)
            or not row[column].strip()
        ):

            raise ValueError(
                f"Metadado invalido: {column}"
            )

    if (
        row["home_team"].strip().casefold()
        == row["away_team"].strip().casefold()
    ):

        raise ValueError(
            "As equipes devem ser diferentes."
        )

    date = pd.to_datetime(
        row["date"],
        errors="raise",
    )

    if pd.isna(date):

        raise ValueError(
            "Data da partida invalida."
        )

    return True


def extract_match_metadata(match_data):

    validate_match_data(match_data)

    row = match_data.iloc[0]

    return {
        "match_id": str(row["match_id"]),

        "season": str(row["season"]),

        "date": pd.Timestamp(
            row["date"]
        ).strftime("%Y-%m-%d"),

        "home_team": row["home_team"].strip(),

        "away_team": row["away_team"].strip(),

        "league": "Premier League",
    }


def extract_match_features(match_data):

    validate_match_data(match_data)

    feature_names = get_original_feature_names()

    return match_data[feature_names].copy()

def predict_match(match_data, top_n=5):

    metadata = extract_match_metadata(
        match_data
    )

    X = extract_match_features(
        match_data
    )

    model = get_model_information()

    analysis = generate_match_analysis(
        X,
        metadata["home_team"],
        metadata["away_team"],
        top_n=top_n,
    )

    probabilities = analysis["probabilities"]

    predicted_class = analysis[
        "predicted_class"
    ]

    tied_classes = analysis["tied_classes"]

    unique_prediction = (
        predicted_class
        if len(tied_classes) == 1
        else None
    )

    response = {
        "schema_version": SCHEMA_VERSION,

        "match": metadata,

        "model": {
            "name": model["model_name"],

            "version": model["model_version"],

            "scenario": model["scenario"],

            "original_features": model[
                "original_features"
            ],

            "transformed_features": model[
                "transformed_features"
            ],
        },

        "prediction": {
            "predicted_class": unique_prediction,

            "tied_classes": tied_classes,

            "highest_probability": max(
                probabilities.values()
            ),

            "probabilities": probabilities,

            "percentages": {
                name: value * 100
                for name, value in (
                    probabilities.items()
                )
            },
        },

        "explanation": {
            "summary": analysis["summary"],

            "outcomes": analysis["analyses"],
        },

        "data_quality": {
            **analysis["data_quality"],

            "description": analysis[
                "data_quality_text"
            ],
        },

        "validation": {
            "additivity_valid": analysis[
                "additivity_valid"
            ],

            "probability_sum": sum(
                probabilities.values()
            ),
        },

        "limitations": analysis["limitations"],
    }

    validate_prediction_response(response)

    return response


def validate_prediction_response(response):

    probabilities = response[
        "prediction"
    ]["probabilities"]

    expected_classes = {
        "away_win",
        "draw",
        "home_win",
    }

    if set(probabilities) != expected_classes:

        raise ValueError(
            "Classes de previsao invalidas."
        )

    if any(
        not 0 <= value <= 1
        for value in probabilities.values()
    ):

        raise ValueError(
            "Probabilidades invalidas."
        )

    if abs(
        sum(probabilities.values()) - 1
    ) > 1e-6:

        raise ValueError(
            "A soma das probabilidades deve ser 1."
        )

    if not response["validation"][
        "additivity_valid"
    ]:

        raise ValueError(
            "Aditividade SHAP invalida."
        )

    if set(
        response["explanation"]["outcomes"]
    ) != expected_classes:

        raise ValueError(
            "Explicacoes incompletas."
        )

    quality = response["data_quality"]

    if (
        quality["available_features"]
        + quality["missing_features"]
        != quality["original_features"]
    ):

        raise ValueError(
            "Qualidade dos dados inconsistente."
        )

    json.dumps(
        response,
        ensure_ascii=False,
        allow_nan=False,
    )

    return True


def predict_match_json(match_data, top_n=5):

    response = predict_match(
        match_data,
        top_n=top_n,
    )

    return json.dumps(
        response,
        ensure_ascii=False,
        allow_nan=False,
        indent=4,
    )