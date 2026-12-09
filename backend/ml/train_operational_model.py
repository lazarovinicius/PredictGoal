import json
import time
import platform

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier

from backend.ml.config import (
    CLASS_ORDER,
    EXPECTED_FEATURES,
    EXPECTED_MATCHES,
    MODEL_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    DATASET_PATH,
)

from backend.ml.freeze_model import (
    FREEZE_PATH,
    HISTORICAL_PATH,
    load_json,
    calculate_sha256,
    verify_frozen_configuration,
)

from backend.ml.split_data import (
    load_dataset,
    get_feature_columns,
)

from backend.ml.preprocessing import (
    create_model_pipeline,
    validate_transformed_data,
)

from backend.ml.metrics import (
    validate_probabilities,
)

from backend.explainability.model_loader import (
    validate_model_integrity,
)


OPERATIONAL_MODEL_NAME = (
    "random_forest_operational"
)

OPERATIONAL_MODEL_VERSION = "1.0.0"

OPERATIONAL_MODEL_PATH = (
    MODELS_DIR / "random_forest_operational.joblib"
)

OPERATIONAL_REPORT_PATH = (
    REPORTS_DIR / "operational_training_report.json"
)

EXPECTED_TRAIN_MATCHES = 3800

EXPECTED_TRAIN_SEASONS = 10

EXPECTED_TRAIN_END = "2026-05-24"

def validate_scientific_configuration():
    """Verifica a integridade da base cientifica."""

    verify_frozen_configuration()

    validate_model_integrity()

    configuration = load_json(FREEZE_PATH)

    if configuration["calibration"] != "original":
        raise ValueError(
            "Calibracao inesperada."
        )

    if configuration["feature_count"] != EXPECTED_FEATURES:
        raise ValueError(
            "Quantidade incorreta de features."
        )

    if configuration["class_order"] != CLASS_ORDER:
        raise ValueError(
            "Classes inconsistentes."
        )

    if configuration["preprocessing"] != {
        "imputation": "median",
        "missing_indicators": True,
        "scaling": False,
    }:
        raise ValueError(
            "Pre-processamento inconsistente."
        )

    if (
        OPERATIONAL_MODEL_PATH.resolve()
        == MODEL_PATH.resolve()
    ):
        raise ValueError(
            "Risco de sobrescrever o modelo cientifico."
        )

    return configuration

def prepare_operational_training_data(configuration):
    """Prepara os dados historicos para treinamento."""

    dataset = load_dataset()

    features = get_feature_columns(dataset)

    if len(dataset) != EXPECTED_TRAIN_MATCHES:
        raise ValueError(
            "Quantidade incorreta de partidas."
        )

    if dataset["season"].nunique() != EXPECTED_TRAIN_SEASONS:
        raise ValueError(
            "Quantidade incorreta de temporadas."
        )

    expected_seasons = (
        configuration["train_seasons"]
        + configuration["test_seasons"]
    )

    if sorted(dataset["season"].unique()) != sorted(expected_seasons):
        raise ValueError(
            "Temporadas de treinamento inconsistentes."
        )

    if features != configuration["feature_columns"]:
        raise ValueError(
            "Caracteristicas diferentes da configuracao congelada."
        )

    if dataset["match_id"].duplicated().any():
        raise ValueError(
            "Partidas duplicadas."
        )

    if str(dataset["date"].max().date()) != EXPECTED_TRAIN_END:
        raise ValueError(
            "Data final de treinamento incorreta."
        )

    if set(dataset["target"]) != set(CLASS_ORDER):
        raise ValueError(
            "Classes de treinamento inconsistentes."
        )

    X_train = dataset[features].copy()

    y_train = dataset["target"].copy()

    if X_train.isna().all().any():
        raise ValueError(
            "Caracteristicas totalmente ausentes."
        )

    if np.isinf(X_train.to_numpy(dtype=float)).any():
        raise ValueError(
            "Valores infinitos encontrados."
        )

    if y_train.isna().any():
        raise ValueError(
            "Targets ausentes."
        )

    return {
        "dataset": dataset,
        "X_train": X_train,
        "y_train": y_train,
        "feature_columns": features,
        "train_seasons": expected_seasons,
        "train_matches": len(dataset),
        "train_start": str(
            dataset["date"].min().date()
        ),
        "train_end": str(
            dataset["date"].max().date()
        ),
    }

def create_operational_pipeline(configuration):
    """Cria o pipeline do modelo operacional."""

    model = RandomForestClassifier(
        **configuration["parameters"]
    )

    pipeline = create_model_pipeline(
        model,
        scale=False,
    )

    return pipeline

def train_operational_model(configuration, data):
    """Treina o Random Forest operacional."""

    X_train = data["X_train"]
    y_train = data["y_train"]

    pipeline = create_operational_pipeline(
        configuration
    )

    start = time.perf_counter()

    pipeline.fit(
        X_train,
        y_train,
    )

    elapsed = time.perf_counter() - start

    if pipeline.classes_.tolist() != CLASS_ORDER:
        raise ValueError(
            "Classes do modelo inconsistentes."
        )

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(
        X_train
    )

    validate_transformed_data(
        X_train,
        X_transformed,
        "operacional",
    )

    feature_names = (
        preprocessor.get_feature_names_out()
        .tolist()
    )

    if len(feature_names) != X_transformed.shape[1]:
        raise ValueError(
            "Nomes das features inconsistentes."
        )

    if model.n_features_in_ != len(feature_names):
        raise ValueError(
            "Dimensoes do modelo inconsistentes."
        )

    if len(model.estimators_) != configuration[
        "parameters"
    ]["n_estimators"]:
        raise ValueError(
            "Quantidade de arvores incorreta."
        )

    probabilities = validate_probabilities(
        pipeline.predict_proba(X_train)
    )

    if probabilities.shape != (len(X_train), 3):
        raise ValueError(
            "Dimensoes das probabilidades incorretas."
        )

    training_accuracy = float(
        pipeline.score(X_train, y_train)
    )

    validate_model_integrity()

    return {
        "pipeline": pipeline,
        "training_seconds": elapsed,
        "training_accuracy": training_accuracy,
        "original_features": X_train.shape[1],
        "transformed_features": X_transformed.shape[1],
        "transformed_feature_names": feature_names,
        "missing_indicators": (
            X_transformed.shape[1]
            - X_train.shape[1]
        ),
        "trees": len(model.estimators_),
        "classes": pipeline.classes_.tolist(),
        "validation_passed": True,
    }

def save_operational_model(configuration, data, result):
    """Salva o modelo operacional separadamente."""

    if not result["validation_passed"]:
        raise ValueError(
            "Modelo operacional nao validado."
        )

    validate_model_integrity()

    if (
        OPERATIONAL_MODEL_PATH.resolve()
        == MODEL_PATH.resolve()
    ):
        raise ValueError(
            "Risco de sobrescrever o modelo cientifico."
        )

    artifact = {
        "pipeline": result["pipeline"],
        "model_name": OPERATIONAL_MODEL_NAME,
        "model_version": OPERATIONAL_MODEL_VERSION,
        "purpose": "operational",
        "league": configuration["league"],
        "scenario": configuration["scenario"],
        "parameters": configuration["parameters"],
        "calibration": configuration["calibration"],
        "feature_columns": data["feature_columns"],
        "transformed_feature_names": (
            result["transformed_feature_names"]
        ),
        "classes": result["classes"],
        "train_matches": data["train_matches"],
        "train_seasons": data["train_seasons"],
        "train_start": data["train_start"],
        "train_end": data["train_end"],
        "original_features": result["original_features"],
        "transformed_features": result["transformed_features"],
        "missing_indicators": result["missing_indicators"],
        "training_accuracy": result["training_accuracy"],
        "dataset_sha256": calculate_sha256(
            DATASET_PATH
        ),
        "frozen_config_sha256": calculate_sha256(
            FREEZE_PATH
        ),
        "scientific_test_matches_in_training": 760,
        "independent_test_evaluated": False,
        "provisional_data_used": False,
        "trained_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    OPERATIONAL_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OPERATIONAL_MODEL_PATH.open("xb") as file:

        joblib.dump(
            artifact,
            file,
            compress=3,
        )

    restored = joblib.load(
        OPERATIONAL_MODEL_PATH
    )

    sample = data["X_train"].tail(20)

    original_probabilities = result[
        "pipeline"
    ].predict_proba(sample)

    restored_probabilities = restored[
        "pipeline"
    ].predict_proba(sample)

    if not np.allclose(
        original_probabilities,
        restored_probabilities,
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            "Falha na serializacao operacional."
        )

    validate_model_integrity()

    return {
        "filename": OPERATIONAL_MODEL_PATH.name,
        "size_bytes": (
            OPERATIONAL_MODEL_PATH.stat().st_size
        ),
        "sha256": calculate_sha256(
            OPERATIONAL_MODEL_PATH
        ),
        "serialization_verified": True,
    }

def build_operational_training_report(
    configuration,
    data,
    result,
    model_artifact,
):
    """Constroi o relatorio de treinamento operacional."""

    report = {
        "project": "PredictGoal",
        "model_name": OPERATIONAL_MODEL_NAME,
        "model_version": OPERATIONAL_MODEL_VERSION,
        "purpose": "operational",
        "league": configuration["league"],
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "training": {
            "matches": data["train_matches"],
            "seasons": data["train_seasons"],
            "start": data["train_start"],
            "end": data["train_end"],
            "seconds": result["training_seconds"],
            "accuracy": result["training_accuracy"],
        },

        "features": {
            "original": result["original_features"],
            "transformed": result["transformed_features"],
            "missing_indicators": result["missing_indicators"],
        },

        "parameters": configuration["parameters"],
        "preprocessing": configuration["preprocessing"],
        "calibration": configuration["calibration"],
        "classes": result["classes"],
        "trees": result["trees"],

        "class_distribution": {
            str(key): int(value)
            for key, value in data[
                "y_train"
            ].value_counts().sort_index().items()
        },

        "integrity": {
            "dataset_sha256": calculate_sha256(
                DATASET_PATH
            ),
            "historical_sha256": calculate_sha256(
                HISTORICAL_PATH
            ),
            "frozen_config_sha256": calculate_sha256(
                FREEZE_PATH
            ),
            "scientific_model_sha256": calculate_sha256(
                MODEL_PATH
            ),
        },

        "model_artifact": model_artifact,

        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },

        "scientific_test_matches_in_training": 760,
        "independent_test_evaluated": False,
        "provisional_data_used": False,
        "scientific_model_preserved": True,
        "hyperparameters_changed": False,
        "validation_passed": True,

        "limitations": [
            "Acuracia calculada no treinamento.",
            "Sem avaliacao independente operacional.",
            "Restrito a Premier League.",
            "Desempenho futuro ainda desconhecido.",
            "Baixo recall de empate no modelo cientifico.",
        ],
    }

    json.dumps(report, allow_nan=False)

    return report

def run_operational_training():
    """Executa o treinamento operacional completo."""

    start = time.perf_counter()

    for path in [
        OPERATIONAL_MODEL_PATH,
        OPERATIONAL_REPORT_PATH,
    ]:
        if path.exists():
            raise FileExistsError(
                f"Arquivo operacional ja existente: {path}"
            )

    print("=" * 65)
    print("PREDICTGOAL - TREINAMENTO OPERACIONAL")
    print("=" * 65)

    configuration = validate_scientific_configuration()

    print("\nIntegridade cientifica: Aprovada")

    data = prepare_operational_training_data(
        configuration
    )

    print("Partidas:", data["train_matches"])
    print("Temporadas:", len(data["train_seasons"]))
    print("Features:", len(data["feature_columns"]))

    print("\nTreinando Random Forest operacional...")

    result = train_operational_model(
        configuration,
        data,
    )

    print("Treinamento concluido!")

    model_artifact = save_operational_model(
        configuration,
        data,
        result,
    )

    verify_frozen_configuration()

    validate_model_integrity()

    report = build_operational_training_report(
        configuration,
        data,
        result,
        model_artifact,
    )

    report["elapsed_seconds"] = (
        time.perf_counter() - start
    )

    OPERATIONAL_REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OPERATIONAL_REPORT_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("RESULTADO DO TREINAMENTO")
    print("=" * 65)

    print("Modelo:", OPERATIONAL_MODEL_NAME)
    print("Versao:", OPERATIONAL_MODEL_VERSION)
    print("Arvores:", result["trees"])

    print(
        "Acuracia de treinamento:",
        f"{result['training_accuracy']:.2%}",
    )

    print(
        "Features transformadas:",
        result["transformed_features"],
    )

    print(
        "Indicadores de ausencia:",
        result["missing_indicators"],
    )

    print("Serializacao verificada: Sim")
    print("Modelo cientifico preservado: Sim")
    print("Dados provisorios utilizados: Nao")
    print("Teste independente realizado: Nao")

    print("\nARQUIVOS GERADOS")

    for path in [
        OPERATIONAL_MODEL_PATH,
        OPERATIONAL_REPORT_PATH,
    ]:
        print(
            path.name,
            "-",
            path.stat().st_size,
            "bytes",
        )

    print(
        "\nTempo total:",
        f"{report['elapsed_seconds']:.2f}s",
    )

    print("\nTreinamento operacional concluido!")

    return report


if __name__ == "__main__":
    run_operational_training()