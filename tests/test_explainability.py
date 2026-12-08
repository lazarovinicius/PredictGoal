import json

import numpy as np
import pandas as pd
import pytest

from backend.ml.freeze_model import (
    prepare_final_split,
)

from backend.explainability.model_loader import (
    load_model,
    get_model_information,
    get_original_feature_names,
    get_transformed_feature_names,
    validate_model_integrity,
    EXPECTED_MODEL_HASH,
)

from backend.explainability.feature_mapper import (
    build_feature_mapping,
    validate_feature_mapping,
    get_mapping_summary,
    map_feature,
)

from backend.explainability.shap_engine import (
    calculate_shap_values,
    get_explainer,
)

from backend.explainability.feature_grouping import (
    group_shap_values,
)

from backend.explainability.match_explainer import (
    explain_match,
)

from backend.explainability.explanation_generator import (
    generate_match_analysis,
)

from backend.services.prediction_service import (
    predict_match,
    predict_match_json,
    validate_prediction_response,
)


@pytest.fixture(scope="module")
def historical_data():

    return prepare_final_split()["train"]


@pytest.fixture(scope="module")
def complete_match(historical_data):

    return historical_data.iloc[[2500]].copy()


@pytest.fixture(scope="module")
def incomplete_match(historical_data):

    return historical_data.iloc[[0]].copy()


@pytest.fixture(scope="module")
def complete_features(complete_match):

    return complete_match[
        get_original_feature_names()
    ].copy()


@pytest.fixture(scope="module")
def shap_result(complete_features):

    return calculate_shap_values(
        complete_features
    )


# ==========================================
# CARREGAMENTO E INTEGRIDADE DO MODELO
# ==========================================


def test_model_integrity():

    assert (
        validate_model_integrity()
        == EXPECTED_MODEL_HASH
    )


def test_model_version():

    information = get_model_information()

    assert information["model_version"] == "1.0.0"

    assert information["model_name"] == (
        "random_forest_optimized"
    )


def test_model_dimensions():

    information = get_model_information()

    assert information["original_features"] == 245

    assert information["transformed_features"] == 359

    assert information["trees"] == 300


def test_model_classes():

    information = get_model_information()

    assert information["classes"] == [0, 1, 2]


def test_model_cache():

    assert load_model() is load_model()


def test_explainer_cache():

    assert get_explainer() is get_explainer()


# ==========================================
# MAPEAMENTO DAS CARACTERISTICAS
# ==========================================


def test_feature_mapping_count():

    mapping = build_feature_mapping()

    assert len(mapping) == 359

    assert validate_feature_mapping(mapping)


def test_feature_mapping_order():

    mapping = build_feature_mapping()

    assert list(mapping) == (
        get_transformed_feature_names()
    )


def test_feature_mapping_unique_labels():

    mapping = build_feature_mapping()

    labels = [
        item["label"]
        for item in mapping.values()
    ]

    assert len(set(labels)) == 359


def test_missing_indicators_count():

    mapping = build_feature_mapping()

    indicators = [
        item
        for item in mapping.values()
        if item["is_missing_indicator"]
    ]

    assert len(indicators) == 114


def test_category_distribution():

    summary = get_mapping_summary()

    expected = {
        "recent_form": 124,
        "venue_form": 62,
        "head_to_head": 102,
        "standings": 39,
        "elo": 8,
        "differences": 24,
    }

    obtained = {
        category: item["total"]
        for category, item in summary.items()
    }

    assert obtained == expected


def test_missing_indicator_mapping():

    result = map_feature(
        "missingindicator_home_last_5_win_rate"
    )

    assert result["is_missing_indicator"] is True

    assert result["category"] == "recent_form"

    assert result["original_name"] == (
        "home_last_5_win_rate"
    )


def test_unknown_feature():

    with pytest.raises(ValueError):

        map_feature("unknown_feature")

# ==========================================
# MOTOR SHAP
# ==========================================


def test_shap_dimensions(shap_result):

    assert shap_result["shap_values"].shape == (
        1, 359, 3
    )

    assert shap_result["base_values"].shape == (
        1, 3
    )

    assert shap_result["probabilities"].shape == (
        1, 3
    )


def test_shap_finite_values(shap_result):

    assert np.isfinite(
        shap_result["shap_values"]
    ).all()

    assert np.isfinite(
        shap_result["base_values"]
    ).all()


def test_shap_probability_bounds(shap_result):

    probabilities = shap_result["probabilities"]

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)


def test_shap_probability_sum(shap_result):

    assert np.allclose(
        shap_result["probabilities"].sum(axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    )


def test_shap_additivity(shap_result):

    reconstructed = (
        shap_result["base_values"]
        + shap_result["shap_values"].sum(axis=1)
    )

    assert np.allclose(
        reconstructed,
        shap_result["probabilities"],
        atol=1e-6,
        rtol=0,
    )

    assert shap_result["additivity_valid"] is True


def test_shap_multiple_matches(historical_data):

    X = historical_data[
        get_original_feature_names()
    ].iloc[[500, 1000, 1500, 2000, 2500]]

    result = calculate_shap_values(X)

    assert result["matches"] == 5

    assert result["shap_values"].shape == (
        5, 359, 3
    )

    assert result["additivity_valid"] is True


# ==========================================
# AGRUPAMENTO ESTATISTICO
# ==========================================


def test_grouped_dimensions(shap_result):

    result = group_shap_values(shap_result)

    assert result["grouped_values"].shape == (
        1, 6, 3
    )

    assert len(result["categories"]) == 6


def test_grouped_additivity(shap_result):

    result = group_shap_values(shap_result)

    reconstructed = (
        result["base_values"]
        + result["grouped_values"].sum(axis=1)
    )

    assert np.allclose(
        reconstructed,
        result["probabilities"],
        atol=1e-6,
        rtol=0,
    )


def test_grouped_contribution_preservation(
    shap_result,
):

    result = group_shap_values(shap_result)

    assert np.allclose(
        result["grouped_values"].sum(axis=1),
        shap_result["shap_values"].sum(axis=1),
        atol=1e-6,
        rtol=0,
    )


def test_grouped_missing_decomposition(
    shap_result,
):

    result = group_shap_values(shap_result)

    assert np.allclose(
        result["grouped_values"],
        result["original_values"]
        + result["missing_values"],
        atol=1e-6,
        rtol=0,
    )


# ==========================================
# EXPLICACOES INDIVIDUAIS
# ==========================================


@pytest.fixture(scope="module")
def match_explanation(complete_features):

    return explain_match(complete_features)


def test_match_explanation_classes(
    match_explanation,
):

    assert set(
        match_explanation["explanations"]
    ) == {
        "away_win",
        "draw",
        "home_win",
    }


def test_match_predicted_class(
    match_explanation,
):

    probabilities = match_explanation[
        "probabilities"
    ]

    expected = max(
        probabilities,
        key=probabilities.get,
    )

    assert (
        match_explanation["predicted_class"]
        == expected
    )


def test_match_individual_contributions(
    match_explanation,
):

    for explanation in (
        match_explanation["explanations"].values()
    ):

        contributions = explanation[
            "all_contributions"
        ]

        assert len(contributions) == 359

        total = sum(
            item["contribution"]
            for item in contributions
        )

        assert np.isclose(
            explanation["base_probability"]
            + total,
            explanation["probability"],
            atol=1e-6,
            rtol=0,
        )


def test_match_factor_directions(
    match_explanation,
):

    for explanation in (
        match_explanation["explanations"].values()
    ):

        positive = explanation[
            "positive_factors"
        ]

        negative = explanation[
            "negative_factors"
        ]

        assert len(positive) <= 5

        assert len(negative) <= 5

        assert all(
            item["contribution"] > 0
            for item in positive
        )

        assert all(
            item["contribution"] < 0
            for item in negative
        )


def test_match_missing_data(incomplete_match):

    X = incomplete_match[
        get_original_feature_names()
    ]

    result = explain_match(X)

    quality = result["data_quality"]

    assert quality["original_features"] == 245

    assert quality["missing_features"] == 114

    assert quality["available_features"] == 131

    for explanation in (
        result["explanations"].values()
    ):

        contributions = explanation[
            "all_contributions"
        ]

        assert sum(
            item["is_imputed"]
            for item in contributions
        ) == 114

        assert sum(
            item["is_missing_indicator"]
            for item in contributions
        ) == 114

# ==========================================
# GERACAO DE EXPLICACOES EM PORTUGUES
# ==========================================

from backend.explainability.explanation_generator import (
    format_percentage,
    format_contribution,
    generate_factor_sentence,
)

from backend.services.prediction_service import (
    validate_match_data,
    extract_match_metadata,
    extract_match_features,
)


@pytest.fixture(scope="module")
def textual_analysis(complete_match):

    row = complete_match.iloc[0]

    X = complete_match[
        get_original_feature_names()
    ]

    return generate_match_analysis(
        X,
        row["home_team"],
        row["away_team"],
    )


def test_percentage_format():

    assert format_percentage(44.699924) == "44,70%"


def test_contribution_format():

    assert format_contribution(15.7439) == (
        "+15,74 p.p."
    )

    assert format_contribution(-1.6872) == (
        "-1,69 p.p."
    )


def test_textual_summary(textual_analysis):

    summary = textual_analysis["summary"]

    assert "Arsenal" in summary

    assert "Manchester City" in summary

    assert "44,70%" in summary


def test_textual_classes(textual_analysis):

    assert set(textual_analysis["analyses"]) == {
        "away_win",
        "draw",
        "home_win",
    }


def test_textual_categories(textual_analysis):

    for analysis in (
        textual_analysis["analyses"].values()
    ):

        assert len(analysis["categories"]) == 6

        assert all(
            isinstance(text, str) and text.strip()
            for text in analysis["categories"]
        )


def test_textual_data_quality(textual_analysis):

    assert "245" in textual_analysis[
        "data_quality_text"
    ]

    assert "100,00%" in textual_analysis[
        "data_quality_text"
    ]


def test_textual_limitations(textual_analysis):

    limitations = textual_analysis["limitations"]

    assert "não garantem" in limitations

    assert "causalidade" in limitations


# ==========================================
# SERVICO DE PREVISAO
# ==========================================


@pytest.fixture(scope="module")
def prediction_response(complete_match):

    return predict_match(complete_match)


def test_service_schema(prediction_response):

    assert prediction_response[
        "schema_version"
    ] == "1.0.0"

    assert set(prediction_response) == {
        "schema_version",
        "match",
        "model",
        "prediction",
        "explanation",
        "data_quality",
        "validation",
        "limitations",
    }


def test_service_metadata(complete_match):

    metadata = extract_match_metadata(
        complete_match
    )

    assert metadata["home_team"] == "Arsenal"

    assert metadata["away_team"] == (
        "Manchester City"
    )

    assert metadata["date"] == "2023-02-15"

    assert metadata["league"] == "Premier League"


def test_service_feature_isolation(complete_match):

    X = extract_match_features(complete_match)

    assert X.shape == (1, 245)

    assert list(X.columns) == (
        get_original_feature_names()
    )

    forbidden = {
        "target",
        "match_id",
        "date",
        "home_goals",
        "away_goals",
        "result",
    }

    assert forbidden.isdisjoint(X.columns)


def test_service_model_version(prediction_response):

    model = prediction_response["model"]

    assert model["version"] == "1.0.0"

    assert model["original_features"] == 245

    assert model["transformed_features"] == 359


def test_service_probabilities(prediction_response):

    prediction = prediction_response["prediction"]

    probabilities = prediction["probabilities"]

    assert np.isclose(
        sum(probabilities.values()),
        1.0,
        atol=1e-6,
        rtol=0,
    )

    assert prediction["predicted_class"] == (
        "away_win"
    )

    for name, value in probabilities.items():

        assert np.isclose(
            prediction["percentages"][name],
            value * 100,
        )


def test_service_validation(prediction_response):

    assert validate_prediction_response(
        prediction_response
    )

    assert prediction_response["validation"][
        "additivity_valid"
    ] is True


def assert_json_equivalent(actual, expected):

    if isinstance(expected, dict):

        assert isinstance(actual, dict)

        assert set(actual) == set(expected)

        for key in expected:

            assert_json_equivalent(
                actual[key],
                expected[key],
            )

    elif isinstance(expected, list):

        assert isinstance(actual, list)

        assert len(actual) == len(expected)

        for a, b in zip(actual, expected):

            assert_json_equivalent(a, b)

    elif isinstance(expected, float):

        assert isinstance(actual, (int, float))

        assert actual == pytest.approx(
            expected,
            abs=1e-10,
            rel=0,
        )

    else:

        assert actual == expected


def test_service_json(
    complete_match,
    prediction_response,
):

    serialized = predict_match_json(
        complete_match
    )

    decoded = json.loads(serialized)

    assert_json_equivalent(
        decoded,
        prediction_response,
    )

    assert validate_prediction_response(decoded)

    roundtrip = json.loads(
        json.dumps(
            decoded,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    assert roundtrip == decoded

# ==========================================
# TRATAMENTO DE ENTRADAS INVALIDAS
# ==========================================


def test_invalid_input_type():

    with pytest.raises(TypeError):

        validate_match_data({})


def test_invalid_empty_match(complete_match):

    with pytest.raises(ValueError):

        validate_match_data(
            complete_match.iloc[0:0]
        )


def test_invalid_multiple_matches(historical_data):

    with pytest.raises(ValueError):

        validate_match_data(
            historical_data.iloc[:2]
        )


def test_invalid_missing_feature(complete_match):

    invalid = complete_match.drop(
        columns=[get_original_feature_names()[0]]
    )

    with pytest.raises(ValueError):

        validate_match_data(invalid)


def test_invalid_same_teams(complete_match):

    invalid = complete_match.copy()

    invalid["away_team"] = invalid["home_team"]

    with pytest.raises(ValueError):

        validate_match_data(invalid)


def test_invalid_infinite_feature(complete_features):

    invalid = complete_features.copy()

    column = invalid.columns[0]

    invalid[column] = float("inf")

    with pytest.raises(ValueError):

        calculate_shap_values(invalid)