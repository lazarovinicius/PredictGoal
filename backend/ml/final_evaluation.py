import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from backend.ml.config import (
    CLASS_ORDER,
    MODEL_PATH,
    REPORTS_DIR,
    RANDOM_STATE,
)

from backend.ml.freeze_model import (
    FREEZE_PATH,
    load_json,
    calculate_sha256,
    prepare_final_split,
    verify_frozen_configuration,
)

from backend.ml.preprocessing import (
    create_model_pipeline,
)

from backend.ml.metrics import (
    evaluate_model,
    validate_probabilities,
)

from backend.ml.calibration import (
    calculate_calibration_metrics,
)


FINAL_MODEL_NAME = "random_forest_optimized"

SUMMARY_PATH = (
    REPORTS_DIR / "final_evaluation_summary.csv"
)

SEASONS_PATH = (
    REPORTS_DIR / "final_evaluation_seasons.csv"
)

PREDICTIONS_PATH = (
    REPORTS_DIR / "final_evaluation_predictions.csv"
)

REPORT_PATH = (
    REPORTS_DIR / "final_evaluation_report.json"
)

EXECUTION_PATH = (
    REPORTS_DIR / "final_evaluation_started.json"
)

PROBABILITY_COLUMNS = [
    "prob_away",
    "prob_draw",
    "prob_home",
]


# ==========================================================
# CRIACAO DOS MODELOS
# ==========================================================

def create_final_models(configuration):

    if configuration["calibration"] != "original":

        raise ValueError(
            "Calibracao diferente da configuracao congelada."
        )

    return {

        "dummy_prior": DummyClassifier(
            strategy="prior",
        ),

        "logistic_regression": create_model_pipeline(
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                random_state=RANDOM_STATE,
                solver="lbfgs",
            ),
            scale=True,
        ),

        FINAL_MODEL_NAME: create_model_pipeline(
            RandomForestClassifier(
                **configuration["parameters"]
            ),
            scale=False,
        ),
    }


# ==========================================================
# METRICAS COMPLEMENTARES
# ==========================================================

def calculate_draw_statistics(y_true, predictions, probabilities):

    y_true = np.asarray(y_true)

    predictions = np.asarray(predictions)

    actual = int(
        (y_true == 1).sum()
    )

    predicted = int(
        (predictions == 1).sum()
    )

    correct = int(
        (
            (y_true == 1)
            & (predictions == 1)
        ).sum()
    )

    return {
        "draw_actual": actual,

        "draw_predicted": predicted,

        "draw_correct": correct,

        "draw_recall": (
            correct / actual
            if actual else 0.0
        ),

        "draw_precision": (
            correct / predicted
            if predicted else 0.0
        ),

        "mean_draw_probability": float(
            probabilities[:, 1].mean()
        ),

        "actual_draw_rate": float(
            (y_true == 1).mean()
        ),
    }


def summarize_evaluation(y_true, evaluation):

    probabilities = validate_probabilities(
        evaluation["probabilities"]
    )

    predictions = evaluation["predictions"]

    calibration = calculate_calibration_metrics(
        y_true,
        probabilities,
    )

    draws = calculate_draw_statistics(
        y_true,
        predictions,
        probabilities,
    )

    return {
        **evaluation["metrics"],

        "macro_ece": calibration["macro_ece"],

        "macro_mce": calibration["macro_mce"],

        "top_label_ece": calibration[
            "top_label_ece"
        ],

        "top_label_mce": calibration[
            "top_label_mce"
        ],

        "correct_predictions": int(
            (
                np.asarray(y_true)
                == np.asarray(predictions)
            ).sum()
        ),

        **draws,
    }


# ==========================================================
# TREINAMENTO
# ==========================================================

def train_final_model(
    model_name,
    model,
    X_train,
    y_train,
):

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    elapsed = time.perf_counter() - start

    if set(model.classes_) != set(CLASS_ORDER):

        raise ValueError(
            f"Classes incorretas: {model_name}"
        )

    print(
        "Modelo treinado:",
        model_name,
        f"- {elapsed:.2f}s",
    )

    return model, elapsed


# ==========================================================
# AVALIACAO INDIVIDUAL
# ==========================================================

def evaluate_final_model(
    model_name,
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    test_metadata,
    training_seconds,
):

    train_evaluation = evaluate_model(
        model,
        X_train,
        y_train,
    )

    test_evaluation = evaluate_model(
        model,
        X_test,
        y_test,
    )

    summary = summarize_evaluation(
        y_test,
        test_evaluation,
    )

    row = {
        "model": model_name,

        "train_matches": len(X_train),

        "test_matches": len(X_test),

        "features": X_train.shape[1],

        "train_accuracy": train_evaluation[
            "metrics"
        ]["accuracy"],

        "train_log_loss": train_evaluation[
            "metrics"
        ]["log_loss"],

        "training_seconds": training_seconds,

        **summary,
    }

    row["accuracy_gap"] = (
        row["train_accuracy"]
        - row["accuracy"]
    )

    row["log_loss_gap"] = (
        row["log_loss"]
        - row["train_log_loss"]
    )

    probabilities = validate_probabilities(
        test_evaluation["probabilities"]
    )

    predictions = (
        test_metadata.copy()
        .reset_index(drop=True)
    )

    predictions["model"] = model_name

    predictions["prediction"] = np.asarray(
        test_evaluation["predictions"],
        dtype=int,
    )

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        predictions[column] = probabilities[
            :, index
        ]

    predictions["correct"] = (
        predictions["target"]
        == predictions["prediction"]
    )

    # Avaliacao por temporada.
    # Nenhum modelo sera treinado novamente.

    season_rows = []

    season_details = {}

    for season in sorted(
        test_metadata["season"].unique()
    ):

        mask = (
            test_metadata["season"] == season
        ).to_numpy()

        season_evaluation = evaluate_model(
            model,
            X_test.iloc[mask],
            y_test.iloc[mask],
        )

        season_summary = summarize_evaluation(
            y_test.iloc[mask],
            season_evaluation,
        )

        season_rows.append({
            "model": model_name,

            "season": season,

            "matches": int(mask.sum()),

            **season_summary,
        })

        season_details[season] = {
            "metrics": season_summary,

            "confusion_matrix": season_evaluation[
                "confusion_matrix"
            ],

            "classification_report": season_evaluation[
                "classification_report"
            ],

            "calibration": calculate_calibration_metrics(
                y_test.iloc[mask],
                season_evaluation["probabilities"],
            ),
        }

    details = {
        "summary": row,

        "confusion_matrix": test_evaluation[
            "confusion_matrix"
        ],

        "classification_report": test_evaluation[
            "classification_report"
        ],

        "calibration": calculate_calibration_metrics(
            y_test,
            probabilities,
        ),

        "seasons": season_details,
    }

    return (
        row,
        predictions,
        season_rows,
        details,
    )


# ==========================================================
# VALIDACAO DAS PREVISOES
# ==========================================================

def validate_final_predictions(predictions):

    if len(predictions) != 2280:

        raise ValueError(
            "Quantidade de previsoes incorreta."
        )

    if predictions["match_id"].nunique() != 760:

        raise ValueError(
            "Quantidade de partidas incorreta."
        )

    if predictions.duplicated(
        ["model", "match_id"]
    ).any():

        raise ValueError(
            "Previsoes duplicadas."
        )

    if predictions.isna().any().any():

        raise ValueError(
            "Valores ausentes nas previsoes."
        )

    expected_models = {
        "dummy_prior",
        "logistic_regression",
        FINAL_MODEL_NAME,
    }

    if set(predictions["model"]) != expected_models:

        raise ValueError(
            "Modelos incorretos."
        )

    reference_ids = None

    for model_name, group in predictions.groupby(
        "model"
    ):

        if len(group) != 760:

            raise ValueError(
                f"Quantidade incorreta: {model_name}"
            )

        if group.groupby(
            "season"
        ).size().to_dict() != {
            "2024-25": 380,
            "2025-26": 380,
        }:

            raise ValueError(
                "Distribuicao incorreta por temporada."
            )

        ids = set(group["match_id"])

        if reference_ids is None:

            reference_ids = ids

        elif ids != reference_ids:

            raise ValueError(
                "Modelos avaliaram partidas diferentes."
            )

    probabilities = validate_probabilities(
        predictions[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)
    )

    expected_predictions = np.asarray(
        CLASS_ORDER
    )[probabilities.argmax(axis=1)]

    if not np.array_equal(
        expected_predictions,
        predictions["prediction"].to_numpy(),
    ):

        raise ValueError(
            "Previsoes inconsistentes."
        )

    if not predictions.groupby(
        "match_id"
    )["target"].nunique().eq(1).all():

        raise ValueError(
            "Targets inconsistentes entre modelos."
        )

    return True


# ==========================================================
# SALVAMENTO DO MODELO DEFINITIVO
# ==========================================================

def save_final_model(
    model,
    configuration,
    summary,
    X_sample,
):

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "pipeline": model,

        "model_name": FINAL_MODEL_NAME,

        "model_version": configuration[
            "model_version"
        ],

        "scenario": configuration["scenario"],

        "league": configuration["league"],

        "parameters": configuration["parameters"],

        "calibration": configuration["calibration"],

        "feature_columns": configuration[
            "feature_columns"
        ],

        "classes": list(CLASS_ORDER),

        "random_state": RANDOM_STATE,

        "train_matches": configuration[
            "train_matches"
        ],

        "train_seasons": configuration[
            "train_seasons"
        ],

        "dataset_sha256": configuration[
            "dataset_sha256"
        ],

        "frozen_config_sha256": calculate_sha256(
            FREEZE_PATH
        ),

        "test_metrics": summary,

        "test_used": True,
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
        compress=3,
    )

    restored = joblib.load(MODEL_PATH)

    original_probabilities = model.predict_proba(
        X_sample
    )

    restored_probabilities = restored[
        "pipeline"
    ].predict_proba(X_sample)

    if not np.allclose(
        original_probabilities,
        restored_probabilities,
    ):

        raise ValueError(
            "Falha na restauracao do modelo."
        )

    return {
        "filename": MODEL_PATH.name,

        "size_bytes": MODEL_PATH.stat().st_size,

        "sha256": calculate_sha256(
            MODEL_PATH
        ),

        "serialization_verified": True,
    }


# ==========================================================
# EXIBICAO DOS RESULTADOS
# ==========================================================

def print_final_metrics(row, details):

    print("\n" + "-" * 65)

    print("Modelo:", row["model"])

    print(
        "Acuracia:",
        f"{row['accuracy']:.2%}",
    )

    print(
        "Balanced Accuracy:",
        f"{row['balanced_accuracy']:.2%}",
    )

    print(
        "Precisao Macro:",
        f"{row['precision_macro']:.2%}",
    )

    print(
        "Recall Macro:",
        f"{row['recall_macro']:.2%}",
    )

    print(
        "F1 Macro:",
        f"{row['f1_macro']:.2%}",
    )

    print(
        "Log Loss:",
        f"{row['log_loss']:.6f}",
    )

    print(
        "Brier Score:",
        f"{row['brier_score']:.6f}",
    )

    print(
        "Macro ECE:",
        f"{row['macro_ece']:.6f}",
    )

    print(
        "Macro MCE:",
        f"{row['macro_mce']:.6f}",
    )

    print(
        "Top Label ECE:",
        f"{row['top_label_ece']:.6f}",
    )

    print(
        "Acuracia de treino:",
        f"{row['train_accuracy']:.2%}",
    )

    print(
        "Gap de acuracia:",
        f"{row['accuracy_gap'] * 100:.2f} p.p.",
    )

    print(
        "Previsoes corretas:",
        row["correct_predictions"],
        "/",
        row["test_matches"],
    )

    print(
        "Empates corretos:",
        row["draw_correct"],
        "/",
        row["draw_actual"],
    )

    print(
        "Empates previstos:",
        row["draw_predicted"],
    )

    print(
        "Probabilidade media de empate:",
        f"{row['mean_draw_probability']:.2%}",
    )

    print(
        "Frequencia real de empate:",
        f"{row['actual_draw_rate']:.2%}",
    )

    print("\nMatriz de confusao:")

    print(
        np.asarray(
            details["confusion_matrix"]
        )
    )


# ==========================================================
# EXECUCAO PRINCIPAL
# ==========================================================

def run_final_evaluation():

    start = time.perf_counter()

    if EXECUTION_PATH.exists():

        raise FileExistsError(
            "A avaliacao final ja foi iniciada. "
            "Nao execute novamente sem investigar."
        )

    output_paths = [
        SUMMARY_PATH,
        SEASONS_PATH,
        PREDICTIONS_PATH,
        REPORT_PATH,
        MODEL_PATH,
    ]

    for path in output_paths:

        if path.exists():

            raise FileExistsError(
                f"Arquivo final ja existente: {path}"
            )

    verify_frozen_configuration()

    configuration = load_json(
        FREEZE_PATH
    )

    split = prepare_final_split()

    train = split["train"]

    test = split["test"]

    features = split["feature_columns"]

    X_train = train[features]

    y_train = train["target"]

    X_test = test[features]

    y_test = test["target"]

    test_metadata = test[[
        "match_id",
        "season",
        "date",
        "home_team",
        "away_team",
        "target",
    ]].copy()

    models = create_final_models(
        configuration
    )

    print("=" * 65)

    print(
        "PREDICTGOAL - AVALIACAO FINAL"
    )

    print("=" * 65)

    print("\nVersao:", configuration["model_version"])

    print("Configuracao congelada: Sim")

    print("Integridade dos dados: Aprovada")

    print("Treinamento:", len(X_train))

    print("Teste final:", len(X_test))

    print("Features:", len(features))

    print("Modelos:", len(models))

    print("\nTREINANDO MODELOS...\n")

    trained_models = {}

    training_times = {}

    # Todos os modelos sao treinados antes
    # de qualquer avaliacao no teste final.

    for model_name, model in models.items():

        trained_model, elapsed = train_final_model(
            model_name,
            model,
            X_train,
            y_train,
        )

        trained_models[model_name] = trained_model

        training_times[model_name] = elapsed

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Registra o inicio do acesso ao teste final.
    # Impede repeticoes acidentais.

    with EXECUTION_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "test_evaluation_started": True,

                "model_version": configuration[
                    "model_version"
                ],

                "frozen_config_sha256": calculate_sha256(
                    FREEZE_PATH
                ),
            },
            file,
            indent=4,
        )

    print("\nAVALIANDO TESTE FINAL...\n")

    rows = []

    prediction_frames = []

    season_rows = []

    model_details = {}

    for model_name, model in trained_models.items():

        (
            row,
            predictions,
            individual_seasons,
            details,
        ) = evaluate_final_model(
            model_name,
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            test_metadata,
            training_times[model_name],
        )

        rows.append(row)

        prediction_frames.append(
            predictions
        )

        season_rows.extend(
            individual_seasons
        )

        model_details[model_name] = details

        print_final_metrics(
            row,
            details,
        )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        ["log_loss", "brier_score"]
    ).reset_index(drop=True)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    predictions = predictions.sort_values(
        ["model", "date", "match_id"]
    ).reset_index(drop=True)

    validate_final_predictions(
        predictions
    )

    seasons = pd.DataFrame(
        season_rows
    )

    final_summary = model_details[
        FINAL_MODEL_NAME
    ]["summary"]

    model_artifact = save_final_model(
        trained_models[FINAL_MODEL_NAME],
        configuration,
        final_summary,
        X_train.head(20),
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    seasons.to_csv(
        SEASONS_PATH,
        index=False,
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    elapsed = time.perf_counter() - start

    report = {
        "model_version": configuration[
            "model_version"
        ],

        "selected_model": FINAL_MODEL_NAME,

        "scenario": configuration["scenario"],

        "configuration_frozen": True,

        "frozen_config_sha256": calculate_sha256(
            FREEZE_PATH
        ),

        "train_matches": len(X_train),

        "test_matches": len(X_test),

        "feature_count": len(features),

        "models_trained": len(trained_models),

        "predictions_count": len(predictions),

        "train_seasons": configuration[
            "train_seasons"
        ],

        "test_seasons": configuration[
            "test_seasons"
        ],

        "summary": summary.to_dict(
            orient="records"
        ),

        "season_summary": seasons.to_dict(
            orient="records"
        ),

        "model_details": model_details,

        "model_artifact": model_artifact,

        "best_test_log_loss_model": summary.iloc[
            0
        ]["model"],

        "test_used": True,

        "model_changed_after_test": False,

        "hyperparameters_changed_after_test": False,

        "elapsed_seconds": elapsed,
    }

    with REPORT_PATH.open(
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

    print("RESULTADO FINAL CONSOLIDADO")

    print("=" * 65)

    columns = [
        "model",
        "accuracy",
        "log_loss",
        "brier_score",
        "f1_macro",
        "macro_ece",
        "draw_correct",
    ]

    print(
        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nRESULTADOS POR TEMPORADA\n")

    season_columns = [
        "model",
        "season",
        "accuracy",
        "log_loss",
        "brier_score",
        "f1_macro",
    ]

    print(
        seasons[season_columns]
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nModelo definitivo:",
        FINAL_MODEL_NAME,
    )

    print(
        "Treinamentos concluidos:",
        len(trained_models),
    )

    print(
        "Previsoes armazenadas:",
        len(predictions),
    )

    print(
        "Modelo salvo:",
        MODEL_PATH,
    )

    print(
        "Serializacao verificada:",
        model_artifact[
            "serialization_verified"
        ],
    )

    print("Teste final utilizado: Sim")

    print("Modelo alterado apos teste: Nao")

    print(
        "Hiperparametros alterados apos teste: Nao"
    )

    print(
        "Tempo total:",
        f"{elapsed:.2f}s",
    )

    print("\nArquivos gerados:")

    for path in output_paths + [EXECUTION_PATH]:

        print(
            path.name,
            "-",
            path.stat().st_size,
            "bytes",
        )

    print(
        "\nAvaliacao final concluida com sucesso!"
    )

    return report


if __name__ == "__main__":

    run_final_evaluation()
