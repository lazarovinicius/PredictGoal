import joblib
import numpy as np
import pandas as pd
import pytest

from backend.ml.config import MODEL_PATH

from backend.ml.temporal_validation import (
    prepare_temporal_folds,
)

from backend.ml.feature_selection import (
    CorrelationFeatureSelector,
)

from backend.ml.calibration import (
    ProbabilityCalibrator,
    apply_temperature,
    calculate_binary_calibration,
)


# ==========================================================
# VALIDACAO TEMPORAL
# ==========================================================

@pytest.mark.parametrize("warmup", [False, True])
def test_temporal_folds(warmup):

    folds = prepare_temporal_folds(
        use_warmup=warmup
    )

    assert len(folds) == 4

    for fold in folds:

        assert len(fold["X_validation"]) == 380

        assert fold["X_train"].shape[1] == 245

        assert fold["X_validation"].shape[1] == 245


def test_temporal_chronology():

    folds = prepare_temporal_folds()

    for fold in folds:

        train = fold["train_metadata"]

        validation = fold["validation_metadata"]

        assert train["date"].max() < (
            validation["date"].min()
        )

        assert not (
            set(train["match_id"])
            & set(validation["match_id"])
        )


def test_reserved_seasons_excluded():

    folds = prepare_temporal_folds()

    reserved = {
        "2023-24",
        "2024-25",
        "2025-26",
    }

    for fold in folds:

        train = fold["train_metadata"]

        validation = fold["validation_metadata"]

        assert not (
            set(train["season"])
            & reserved
        )

        assert not (
            set(validation["season"])
            & reserved
        )


# ==========================================================
# SELECAO DE CARACTERISTICAS
# ==========================================================

def create_correlated_data():

    return pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [2, 4, 6, 8, 10],
        "c": [2, 5, 1, 4, 3],
    })


def test_complete_feature_selection():

    X = create_correlated_data()

    selector = CorrelationFeatureSelector(
        threshold=None
    )

    result = selector.fit_transform(X)

    assert list(result.columns) == [
        "a", "b", "c"
    ]


def test_correlated_feature_removal():

    X = create_correlated_data()

    selector = CorrelationFeatureSelector(
        threshold=0.99
    )

    result = selector.fit_transform(X)

    assert list(result.columns) == [
        "a", "c"
    ]

    assert list(
        selector.removed_features_
    ) == ["b"]


def test_feature_selection_remains_fixed():

    X = create_correlated_data()

    selector = CorrelationFeatureSelector(
        threshold=0.99
    )

    selector.fit(X)

    before = list(
        selector.selected_features_
    )

    validation = X.copy()

    validation["b"] = [
        5, 1, 4, 2, 3
    ]

    selector.transform(validation)

    assert list(
        selector.selected_features_
    ) == before


def test_missing_feature_rejected():

    X = create_correlated_data()

    selector = CorrelationFeatureSelector(
        threshold=0.99
    )

    selector.fit(X)

    with pytest.raises(ValueError):

        selector.transform(
            X.drop(columns=["a"])
        )


# ==========================================================
# CALIBRACAO DE PROBABILIDADES
# ==========================================================

def create_probability_data():

    probabilities = np.array([
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
        [0.20, 0.20, 0.60],
        [0.50, 0.30, 0.20],
        [0.30, 0.50, 0.20],
        [0.20, 0.30, 0.50],
    ])

    targets = np.array([
        0, 1, 2, 0, 1, 2
    ])

    return probabilities, targets


def test_original_calibration():

    probabilities, targets = (
        create_probability_data()
    )

    calibrator = ProbabilityCalibrator(
        method="original"
    )

    calibrator.fit(
        probabilities,
        targets,
    )

    result = calibrator.transform(
        probabilities
    )

    assert np.array_equal(
        probabilities,
        result,
    )


@pytest.mark.parametrize(
    "method",
    ["sigmoid", "isotonic", "temperature"],
)
def test_calibrated_probabilities(method):

    probabilities, targets = (
        create_probability_data()
    )

    calibrator = ProbabilityCalibrator(
        method=method
    )

    calibrator.fit(
        probabilities,
        targets,
    )

    result = calibrator.transform(
        probabilities
    )

    assert result.shape == probabilities.shape

    assert np.isfinite(result).all()

    assert (
        (result >= 0)
        & (result <= 1)
    ).all()

    assert np.allclose(
        result.sum(axis=1),
        1,
    )


def test_temperature_identity():

    probabilities, _ = (
        create_probability_data()
    )

    result = apply_temperature(
        probabilities,
        1.0,
    )

    assert np.allclose(
        probabilities,
        result,
    )


def test_temperature_preserves_prediction():

    probabilities, _ = (
        create_probability_data()
    )

    result = apply_temperature(
        probabilities,
        2.0,
    )

    assert np.array_equal(
        probabilities.argmax(axis=1),
        result.argmax(axis=1),
    )


def test_invalid_temperature():

    probabilities, _ = (
        create_probability_data()
    )

    with pytest.raises(ValueError):

        apply_temperature(
            probabilities,
            0,
        )


def test_perfect_calibration():

    result = calculate_binary_calibration(
        np.array([0, 0, 1, 1]),
        np.array([0.0, 0.0, 1.0, 1.0]),
    )

    assert result["ece"] == pytest.approx(0)

    assert result["mce"] == pytest.approx(0)


from backend.ml.freeze_model import (
    FREEZE_PATH,
    load_json,
    calculate_sha256,
    prepare_final_split,
    verify_frozen_configuration,
)

from backend.ml.final_evaluation import (
    REPORT_PATH,
    PREDICTIONS_PATH,
    EXECUTION_PATH,
    create_final_models,
    calculate_draw_statistics,
    validate_final_predictions,
)


# ==========================================================
# CONGELAMENTO E DIVISAO FINAL
# ==========================================================

def test_frozen_configuration():

    assert verify_frozen_configuration()


def test_final_split():

    split = prepare_final_split()

    train = split["train"]

    test = split["test"]

    assert len(train) == 3040

    assert len(test) == 760

    assert len(
        split["feature_columns"]
    ) == 245

    assert train["date"].max() < (
        test["date"].min()
    )

    assert not (
        set(train["match_id"])
        & set(test["match_id"])
    )


def test_final_model_parameters():

    configuration = load_json(
        FREEZE_PATH
    )

    models = create_final_models(
        configuration
    )

    assert len(models) == 3

    rf = models[
        "random_forest_optimized"
    ].named_steps["model"]

    assert rf.n_estimators == 300

    assert rf.max_depth == 4

    assert rf.min_samples_leaf == 20

    assert rf.min_samples_split == 10

    assert rf.max_features == 0.3

    assert rf.class_weight is None

    assert rf.random_state == 42


# ==========================================================
# METRICAS DE EMPATE
# ==========================================================

def test_draw_statistics():

    targets = np.array([
        0, 1, 1, 2
    ])

    predictions = np.array([
        0, 1, 2, 2
    ])

    probabilities = np.array([
        [0.6, 0.2, 0.2],
        [0.2, 0.6, 0.2],
        [0.1, 0.3, 0.6],
        [0.1, 0.2, 0.7],
    ])

    result = calculate_draw_statistics(
        targets,
        predictions,
        probabilities,
    )

    assert result["draw_actual"] == 2

    assert result["draw_predicted"] == 1

    assert result["draw_correct"] == 1

    assert result["draw_recall"] == 0.5

    assert result["draw_precision"] == 1.0


# ==========================================================
# MODELO DEFINITIVO SALVO
# ==========================================================

@pytest.fixture(scope="module")
def final_artifact():

    if not MODEL_PATH.exists():

        pytest.skip(
            "Modelo definitivo indisponivel localmente."
        )

    return joblib.load(MODEL_PATH)


def test_final_model_metadata(final_artifact):

    assert final_artifact[
        "model_version"
    ] == "1.0.0"

    assert final_artifact[
        "model_name"
    ] == "random_forest_optimized"

    assert final_artifact["scenario"] == "normal"

    assert final_artifact["train_matches"] == 3040

    assert len(
        final_artifact["feature_columns"]
    ) == 245

    assert list(final_artifact["classes"]) == [
        0, 1, 2
    ]


def test_final_model_hash(final_artifact):

    report = load_json(REPORT_PATH)

    assert calculate_sha256(
        MODEL_PATH
    ) == report["model_artifact"]["sha256"]

    assert calculate_sha256(
        FREEZE_PATH
    ) == final_artifact[
        "frozen_config_sha256"
    ]


def test_final_model_structure(final_artifact):

    pipeline = final_artifact["pipeline"]

    rf = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    names = preprocessor.get_feature_names_out(
        final_artifact["feature_columns"]
    )

    assert len(names) == 359

    assert rf.n_features_in_ == 359

    assert len(rf.estimators_) == 300

    assert max(
        tree.get_depth()
        for tree in rf.estimators_
    ) <= 4


def test_final_model_probabilities(final_artifact):

    split = prepare_final_split()

    X = split["train"][
        final_artifact["feature_columns"]
    ].head(10)

    probabilities = final_artifact[
        "pipeline"
    ].predict_proba(X)

    assert probabilities.shape == (10, 3)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1,
    )


# ==========================================================
# RELATORIOS DA AVALIACAO FINAL
# ==========================================================

def test_final_predictions():

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    assert validate_final_predictions(
        predictions
    )


def test_final_evaluation_report():

    report = load_json(REPORT_PATH)

    assert report["test_used"] is True

    assert report[
        "model_changed_after_test"
    ] is False

    assert report[
        "hyperparameters_changed_after_test"
    ] is False

    assert report["test_matches"] == 760

    assert report["predictions_count"] == 2280

    assert report["models_trained"] == 3


def test_final_evaluation_marker():

    assert EXECUTION_PATH.exists()

    marker = load_json(EXECUTION_PATH)

    assert marker[
        "test_evaluation_started"
    ] is True

    assert marker[
        "frozen_config_sha256"
    ] == calculate_sha256(FREEZE_PATH)