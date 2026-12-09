import json

import pandas as pd

from backend.explainability.model_loader import (
    get_original_feature_names,
    get_model_information,
)

from backend.explainability.explanation_generator import (
    generate_match_analysis,
)

from backend.explainability.operational_model_loader import (
    load_operational_model,
    get_operational_original_feature_names,
)


SCHEMA_VERSION = "1.0.0"


REQUIRED_METADATA = [
    "match_id",
    "season",
    "date",
    "home_team",
    "away_team",
]

def get_service_feature_names(
    model_type="scientific",
):

    if model_type == "scientific":

        return get_original_feature_names()

    if model_type == "operational":

        return get_operational_original_feature_names()

    raise ValueError(
        f"Tipo de modelo invalido: {model_type}"
    )

def get_service_model_information(
    model_type="scientific",
):

    if model_type == "scientific":

        return get_model_information()

    if model_type == "operational":

        artifact = load_operational_model()

        return {
            "model_name": artifact["model_name"],

            "model_version": artifact["model_version"],

            "scenario": artifact["scenario"],

            "original_features": artifact[
                "original_features"
            ],

            "transformed_features": artifact[
                "transformed_features"
            ],

            "purpose": artifact["purpose"],

            "train_matches": artifact["train_matches"],

            "independent_test_evaluated": artifact[
                "independent_test_evaluated"
            ],

            "provisional_data_used": artifact[
                "provisional_data_used"
            ],
        }

    raise ValueError(
        f"Tipo de modelo invalido: {model_type}"
    )


def validate_match_data(
    match_data,
    model_type="scientific",
):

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
        + get_service_feature_names(model_type)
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


def extract_match_metadata(
    match_data,
    model_type="scientific",
):

    validate_match_data(
        match_data,
        model_type=model_type,
    )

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


def extract_match_features(
    match_data,
    model_type="scientific",
):

    validate_match_data(
        match_data,
        model_type=model_type,
    )

    feature_names = get_service_feature_names(
        model_type
    )

    return match_data[feature_names].copy()

def predict_match(
    match_data,
    top_n=5,
    model_type="scientific",
):

    metadata = extract_match_metadata(
        match_data,
        model_type=model_type,
    )

    X = extract_match_features(
        match_data,
        model_type=model_type,
    )

    model = get_service_model_information(
        model_type
    )

    analysis = generate_match_analysis(
        X,
        metadata["home_team"],
        metadata["away_team"],
        top_n=top_n,
        model_type=model_type,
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

    if model_type == "operational":

        response["model"].update({
            "purpose": model["purpose"],

            "train_matches": model["train_matches"],

            "independent_test_evaluated": model[
                "independent_test_evaluated"
            ],

            "provisional_data_used": model[
                "provisional_data_used"
            ],
        })

        response["limitations"] += (
            " O modelo operacional foi treinado "
            "com 3800 partidas historicas e ainda "
            "nao possui avaliacao preditiva "
            "independente."
        )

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


def predict_match_json(
    match_data,
    top_n=5,
    model_type="scientific",
):

    response = predict_match(
        match_data,
        top_n=top_n,
        model_type=model_type,
    )

    return json.dumps(
        response,
        ensure_ascii=False,
        allow_nan=False,
        indent=4,
    )