import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from backend.ml.config import (
    CLASS_ORDER,
    METADATA_COLUMNS,
    MODELS_DIR,
    RANDOM_STATE,
)

from backend.ml.split_data import (
    prepare_ml_data,
)

from backend.ml.preprocessing import (
    create_preprocessor,
    create_model_pipeline,
)

from backend.ml.metrics import (
    calculate_metrics,
    calculate_brier_score,
    validate_probabilities,
)

from backend.ml.baseline import (
    create_baseline_models,
)

from backend.ml.train_random_forest import (
    create_random_forest,
    get_feature_importance,
)


# ==========================================================
# FIXTURES
# ==========================================================

@pytest.fixture(scope="module")
def normal_data():

    return prepare_ml_data(
        use_warmup=False
    )


@pytest.fixture(scope="module")
def warmup_data():

    return prepare_ml_data(
        use_warmup=True
    )


@pytest.fixture(scope="module")
def trained_pipeline(normal_data):

    # Modelo reduzido para testes rapidos.

    classifier = RandomForestClassifier(
        n_estimators=20,
        max_depth=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    pipeline = create_model_pipeline(
        classifier
    )

    pipeline.fit(
        normal_data["X_train"],
        normal_data["y_train"],
    )

    return pipeline


# ==========================================================
# DIVISAO DOS DADOS
# ==========================================================

def test_normal_split(normal_data):

    assert normal_data["X_train"].shape == (2660, 245)

    assert normal_data["X_validation"].shape == (380, 245)

    assert normal_data["X_test"].shape == (760, 245)


def test_warmup_split(warmup_data):

    assert warmup_data["X_train"].shape == (2280, 245)

    assert warmup_data["X_validation"].shape == (380, 245)

    assert warmup_data["X_test"].shape == (760, 245)

    assert "2016-17" not in set(
        warmup_data["train_metadata"]["season"]
    )


def test_chronological_order(normal_data):

    train = normal_data["train_metadata"]

    validation = normal_data["validation_metadata"]

    test = normal_data["test_metadata"]

    assert train["date"].max() < validation["date"].min()

    assert validation["date"].max() < test["date"].min()


def test_no_overlap(normal_data):

    train = set(
        normal_data["train_metadata"]["match_id"]
    )

    validation = set(
        normal_data["validation_metadata"]["match_id"]
    )

    test = set(
        normal_data["test_metadata"]["match_id"]
    )

    assert not train.intersection(validation)

    assert not train.intersection(test)

    assert not validation.intersection(test)


def test_metadata_excluded(normal_data):

    features = set(
        normal_data["feature_columns"]
    )

    assert not features.intersection(
        METADATA_COLUMNS
    )

    assert "target" not in features


def test_feature_columns_consistent(normal_data):

    train = normal_data["X_train"].columns

    validation = normal_data["X_validation"].columns

    test = normal_data["X_test"].columns

    assert train.equals(validation)

    assert train.equals(test)


def test_target_classes(normal_data):

    assert set(
        normal_data["y_train"].unique()
    ) == set(CLASS_ORDER)


def test_warmup_evaluation_unchanged(
    normal_data,
    warmup_data,
):

    for key in (
        "X_validation",
        "y_validation",
        "X_test",
        "y_test",
    ):

        assert normal_data[key].equals(
            warmup_data[key]
        )


# ==========================================================
# PRE-PROCESSAMENTO
# ==========================================================

def test_imputation(normal_data):

    preprocessor = create_preprocessor()

    transformed = preprocessor.fit_transform(
        normal_data["X_train"]
    )

    assert transformed.shape[0] == 2660

    assert transformed.shape[1] >= 245

    assert np.isfinite(transformed).all()


def test_medians_only_from_training():

    train = pd.DataFrame(
        {"feature": [1.0, 3.0, np.nan]}
    )

    validation = pd.DataFrame(
        {"feature": [1000.0, np.nan]}
    )

    preprocessor = create_preprocessor()

    preprocessor.fit(train)

    transformed = preprocessor.transform(
        validation
    )

    statistics = (
        preprocessor.named_steps["imputer"]
        .statistics_
    )

    assert statistics[0] == pytest.approx(2.0)

    assert transformed[1, 0] == pytest.approx(2.0)


def test_missing_indicators():

    train = pd.DataFrame(
        {"feature": [1.0, np.nan, 3.0]}
    )

    preprocessor = create_preprocessor()

    transformed = preprocessor.fit_transform(
        train
    )

    assert transformed.shape == (3, 2)

    assert transformed[:, 1].tolist() == [
        0.0,
        1.0,
        0.0,
    ]


def test_scaling(normal_data):

    preprocessor = create_preprocessor(
        scale=True
    )

    transformed = preprocessor.fit_transform(
        normal_data["X_train"]
    )

    assert np.isfinite(transformed).all()

    assert np.allclose(
        transformed.mean(axis=0),
        0,
        atol=1e-8,
    )


# ==========================================================
# METRICAS
# ==========================================================

def test_metrics():

    y = [0, 1, 2]

    probabilities = [
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
    ]

    metrics = calculate_metrics(
        y,
        y,
        probabilities,
    )

    assert metrics["accuracy"] == pytest.approx(1.0)

    assert metrics["f1_macro"] == pytest.approx(1.0)

    assert metrics["log_loss"] == pytest.approx(
        -np.log(0.8)
    )

    assert metrics["brier_score"] == pytest.approx(0.06)


def test_perfect_brier_score():

    probabilities = np.eye(3)

    score = calculate_brier_score(
        [0, 1, 2],
        probabilities,
    )

    assert score == pytest.approx(0.0)


@pytest.mark.parametrize(
    "probabilities",
    [
        [[0.2, 0.2, 0.2]],
        [[-0.1, 0.5, 0.6]],
        [[np.nan, 0.5, 0.5]],
        [[0.5, 0.5]],
    ],
)
def test_invalid_probabilities(probabilities):

    with pytest.raises(ValueError):

        validate_probabilities(
            probabilities
        )


# ==========================================================
# MODELOS
# ==========================================================

def test_baseline_creation():

    models = create_baseline_models()

    assert set(models) == {
        "dummy_majority",
        "dummy_prior",
        "logistic_regression",
    }


def test_random_forest_configuration():

    pipeline = create_random_forest()

    model = pipeline.named_steps["model"]

    assert model.n_estimators == 300

    assert model.random_state == RANDOM_STATE


def test_random_forest_probabilities(
    normal_data,
    trained_pipeline,
):

    sample = normal_data["X_validation"].head(20)

    probabilities = trained_pipeline.predict_proba(
        sample
    )

    assert probabilities.shape == (20, 3)

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
    )

    assert list(trained_pipeline.classes_) == CLASS_ORDER


def test_feature_importance(
    normal_data,
    trained_pipeline,
):

    importance = get_feature_importance(
        trained_pipeline,
        normal_data["feature_columns"],
    )

    assert len(importance) >= 245

    assert importance["importance"].ge(0).all()

    assert importance["importance"].sum() == pytest.approx(
        1.0
    )


def test_model_serialization(
    normal_data,
    trained_pipeline,
    tmp_path,
):

    path = tmp_path / "test_model.joblib"

    joblib.dump(
        trained_pipeline,
        path,
    )

    loaded = joblib.load(path)

    sample = normal_data["X_validation"].head(10)

    assert np.allclose(
        trained_pipeline.predict_proba(sample),
        loaded.predict_proba(sample),
    )


# ==========================================================
# MODELOS REAIS SALVOS
# ==========================================================

@pytest.mark.parametrize(
    "scenario",
    ["normal", "warmup"],
)
def test_saved_random_forest(
    scenario,
    normal_data,
):

    path = (
        MODELS_DIR
        / f"random_forest_{scenario}.joblib"
    )

    if not path.exists():

        pytest.skip(
            "Modelo local ainda nao gerado."
        )

    artifact = joblib.load(path)

    assert artifact["scenario"] == scenario

    assert artifact["model_name"] == "random_forest"

    assert artifact["test_used"] is False

    assert artifact["classes"] == CLASS_ORDER

    assert artifact["feature_columns"] == (
        normal_data["feature_columns"]
    )

    sample = normal_data["X_validation"].head(20)

    probabilities = artifact[
        "pipeline"
    ].predict_proba(sample)

    assert probabilities.shape == (20, 3)

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
    )
