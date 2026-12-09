import numpy as np
import pytest

from unittest.mock import patch

from backend.ml.split_data import load_dataset

from backend.explainability.model_loader import (
    validate_model_integrity,
)

from backend.explainability.operational_model_loader import (
    validate_operational_model_integrity,
    load_operational_model,
    get_operational_pipeline,
    get_operational_original_feature_names,
    get_operational_transformed_feature_names,
)

from backend.explainability.shap_engine import (
    calculate_shap_values,
    validate_input,
)

from backend.explainability.feature_mapper import (
    build_feature_mapping,
)

from backend.explainability.feature_grouping import (
    calculate_grouped_shap,
)

from backend.explainability.match_explainer import (
    explain_match,
)

from backend.explainability.explanation_generator import (
    generate_match_analysis,
)

import json

from backend.services.prediction_service import (
    predict_match,
    predict_match_json,
    validate_prediction_response,
    extract_match_features,
)

@pytest.fixture(scope="module")
def sample_match():

    return load_dataset().iloc[[2500]].copy()

def test_scientific_model_integrity():

    assert validate_model_integrity() == (
        "171be370567c6a0d727ad657efa96d069"
        "c7cbabeb99895e93f9df920969d4d69"
    )


def test_operational_model_integrity():

    assert validate_operational_model_integrity() == (
        "fa2e1033b0afdb9ba8d4b81e05c43f2a4"
        "25b84d17a9695a353c20f588fee6d44"
    )


def test_operational_model_metadata():

    artifact = load_operational_model()

    assert artifact["model_name"] == (
        "random_forest_operational"
    )

    assert artifact["model_version"] == "1.0.0"

    assert artifact["purpose"] == "operational"

    assert artifact["train_matches"] == 3800

    assert artifact["classes"] == [0, 1, 2]


def test_operational_training_governance():

    artifact = load_operational_model()

    assert artifact["independent_test_evaluated"] is False

    assert artifact["provisional_data_used"] is False

    assert artifact[
        "scientific_test_matches_in_training"
    ] == 760


def test_operational_feature_dimensions():

    assert len(
        get_operational_original_feature_names()
    ) == 245

    assert len(
        get_operational_transformed_feature_names()
    ) == 359


def test_operational_tree_count():

    pipeline = get_operational_pipeline()

    model = pipeline.named_steps["model"]

    assert len(model.estimators_) == 300

def test_operational_probabilities(sample_match):

    X = validate_input(
        sample_match,
        model_type="operational",
    )

    probabilities = (
        get_operational_pipeline().predict_proba(X)
    )

    assert probabilities.shape == (1, 3)

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0,
    )


def test_operational_shap_dimensions(sample_match):

    result = calculate_shap_values(
        sample_match,
        model_type="operational",
    )

    assert result["shap_values"].shape == (
        1, 359, 3
    )

    assert result["base_values"].shape == (1, 3)

    assert np.isfinite(
        result["shap_values"]
    ).all()


def test_operational_shap_additivity(sample_match):

    result = calculate_shap_values(
        sample_match,
        model_type="operational",
    )

    reconstructed = (
        result["base_values"]
        + result["shap_values"].sum(axis=1)
    )

    assert result["additivity_valid"] is True

    assert np.allclose(
        reconstructed,
        result["probabilities"],
        atol=1e-6,
        rtol=0,
    )

    assert result["max_additivity_error"] < 1e-6


def test_operational_shap_matches_pipeline(
    sample_match,
):

    result = calculate_shap_values(
        sample_match,
        model_type="operational",
    )

    X = validate_input(
        sample_match,
        model_type="operational",
    )

    expected = (
        get_operational_pipeline().predict_proba(X)
    )

    assert np.allclose(
        result["probabilities"],
        expected,
        atol=1e-10,
        rtol=0,
    )

def test_operational_feature_mapping():

    mapping = build_feature_mapping(
        model_type="operational"
    )

    assert len(mapping) == 359

    assert mapping == build_feature_mapping(
        model_type="scientific"
    )

    assert sum(
        item["is_missing_indicator"]
        for item in mapping.values()
    ) == 114


def test_operational_grouped_shap(sample_match):

    result = calculate_grouped_shap(
        sample_match,
        model_type="operational",
    )

    assert result["grouped_values"].shape == (
        1, 6, 3
    )

    assert len(result["categories"]) == 6

    assert result["additivity_valid"] is True

    assert np.allclose(
        result["grouped_values"],
        result["original_values"]
        + result["missing_values"],
        atol=1e-6,
        rtol=0,
    )

    assert np.allclose(
        result["base_values"]
        + result["grouped_values"].sum(axis=1),
        result["probabilities"],
        atol=1e-6,
        rtol=0,
    )

def test_operational_match_explanation(sample_match):

    result = explain_match(
        sample_match,
        model_type="operational",
    )

    assert result["additivity_valid"] is True

    assert len(result["explanations"]) == 3

    assert set(result["probabilities"]) == {
        "away_win",
        "draw",
        "home_win",
    }

    assert result["predicted_class"] == max(
        result["probabilities"],
        key=result["probabilities"].get,
    )

    for explanation in result["explanations"].values():

        assert len(
            explanation["all_contributions"]
        ) == 359

        assert len(explanation["categories"]) == 6

        assert explanation["additivity_valid"] is True

        assert np.isclose(
            explanation["reconstructed_probability"],
            explanation["probability"],
            atol=1e-6,
            rtol=0,
        )

def test_operational_analysis_in_portuguese(
    sample_match,
):

    row = sample_match.iloc[0]

    result = generate_match_analysis(
        sample_match,
        row["home_team"],
        row["away_team"],
        top_n=3,
        model_type="operational",
    )

    assert result["additivity_valid"] is True

    assert row["home_team"] in result["summary"]

    assert row["away_team"] in result["summary"]

    assert len(result["analyses"]) == 3

    assert "probabilidade" in result["limitations"]

    for analysis in result["analyses"].values():

        assert len(analysis["categories"]) == 6

        assert len(analysis["positive_factors"]) <= 3

        assert len(analysis["negative_factors"]) <= 3

        assert np.isclose(
            analysis["base_probability"]
            + analysis["total_contribution_pp"] / 100,
            analysis["probability"],
            atol=1e-6,
            rtol=0,
        )

def test_operational_independence(sample_match):

    row = sample_match.iloc[0]

    with patch(
        "backend.explainability.model_loader.load_model",
        side_effect=RuntimeError(
            "Carregamento cientifico bloqueado"
        ),
    ) as blocked_loader:

        result = generate_match_analysis(
            sample_match,
            row["home_team"],
            row["away_team"],
            model_type="operational",
        )

        assert result["additivity_valid"] is True

        blocked_loader.assert_not_called()

def test_operational_prediction_service(sample_match):

    result = predict_match(
        sample_match,
        model_type="operational",
    )

    assert result["model"]["name"] == (
        "random_forest_operational"
    )

    assert result["model"]["train_matches"] == 3800

    assert result["model"]["purpose"] == "operational"

    assert result["model"][
        "independent_test_evaluated"
    ] is False

    assert result["validation"]["additivity_valid"]

    assert validate_prediction_response(result)


def test_operational_service_probabilities(sample_match):

    result = predict_match(
        sample_match,
        model_type="operational",
    )

    X = extract_match_features(
        sample_match,
        model_type="operational",
    )

    expected = (
        get_operational_pipeline().predict_proba(X)[0]
    )

    probabilities = result["prediction"]["probabilities"]

    actual = [
        probabilities["away_win"],
        probabilities["draw"],
        probabilities["home_win"],
    ]

    assert np.allclose(
        actual,
        expected,
        atol=1e-10,
        rtol=0,
    )


def test_operational_prediction_json(sample_match):

    result = predict_match_json(
        sample_match,
        model_type="operational",
    )

    decoded = json.loads(result)

    assert decoded["model"]["purpose"] == "operational"

    assert validate_prediction_response(decoded)


def test_operational_service_independence(sample_match):

    with patch(
        "backend.explainability.model_loader.load_model",
        side_effect=RuntimeError(
            "Modelo cientifico bloqueado"
        ),
    ) as blocked_loader:

        result = predict_match(
            sample_match,
            model_type="operational",
        )

        assert result["validation"]["additivity_valid"]

        blocked_loader.assert_not_called()


def test_invalid_service_model_type(sample_match):

    with pytest.raises(ValueError):

        predict_match(
            sample_match,
            model_type="invalid",
        )