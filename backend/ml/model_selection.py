import json
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from backend.ml.config import (
    CLASS_ORDER,
    REPORTS_DIR,
    RANDOM_FOREST_PARAMS,
)

from backend.ml.split_data import prepare_ml_data

from backend.ml.preprocessing import (
    create_model_pipeline,
)

from backend.ml.metrics import evaluate_model

from backend.ml.calibration import (
    calculate_calibration_metrics,
)

from backend.ml.baseline import (
    create_baseline_models,
)


FINAL_CANDIDATE_PARAMS = {
    **RANDOM_FOREST_PARAMS,
    "max_depth": 4,
    "min_samples_leaf": 20,
    "max_features": 0.3,
    "class_weight": None,
}

EXPECTED_VALIDATION_MATCHES = 380

SCENARIOS = (
    "normal",
    "warmup",
)


# ==========================================================
# CRIACAO DO MODELO CANDIDATO
# ==========================================================

def create_candidate_model():

    model = RandomForestClassifier(
        **FINAL_CANDIDATE_PARAMS
    )

    return create_model_pipeline(
        model,
        scale=False,
    )


# ==========================================================
# AVALIACAO DE UM MODELO
# ==========================================================

def evaluate_candidate(
    model,
    data,
    scenario,
    model_name,
):

    X_train = data["X_train"]

    y_train = data["y_train"]

    X_validation = data["X_validation"]

    y_validation = data["y_validation"]

    train_metadata = data["train_metadata"]

    validation_metadata = data[
        "validation_metadata"
    ]

    if len(X_validation) != EXPECTED_VALIDATION_MATCHES:

        raise ValueError(
            "Quantidade incorreta de partidas."
        )

    if set(validation_metadata["season"]) != {
        "2023-24"
    }:

        raise ValueError(
            "Temporada de validacao incorreta."
        )

    if (
        train_metadata["date"].max()
        >= validation_metadata["date"].min()
    ):

        raise ValueError(
            "Vazamento temporal detectado."
        )

    if (
        set(train_metadata["match_id"])
        & set(validation_metadata["match_id"])
    ):

        raise ValueError(
            "Partidas compartilhadas entre conjuntos."
        )

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    training_seconds = (
        time.perf_counter() - start
    )

    train_result = evaluate_model(
        model,
        X_train,
        y_train,
    )

    validation_result = evaluate_model(
        model,
        X_validation,
        y_validation,
    )

    probabilities = np.asarray(
        validation_result["probabilities"],
        dtype=float,
    )

    predictions = np.asarray(
        validation_result["predictions"],
        dtype=int,
    )

    y_true = np.asarray(
        y_validation,
        dtype=int,
    )

    calibration = calculate_calibration_metrics(
        y_true,
        probabilities,
        n_bins=10,
    )

    matrix = np.asarray(
        validation_result["confusion_matrix"],
        dtype=int,
    )

    if matrix.shape != (3, 3):

        raise ValueError(
            "Matriz de confusao invalida."
        )

    if matrix.sum() != EXPECTED_VALIDATION_MATCHES:

        raise ValueError(
            "Quantidade incorreta na matriz."
        )

    draw_actual = int(
        (y_true == 1).sum()
    )

    draw_predicted = int(
        (predictions == 1).sum()
    )

    draw_correct = int(
        (
            (y_true == 1)
            & (predictions == 1)
        ).sum()
    )

    train_metrics = train_result["metrics"]

    validation_metrics = validation_result[
        "metrics"
    ]

    row = {
        "scenario": scenario,

        "model": model_name,

        "calibration": "original",

        "train_matches": len(X_train),

        "validation_matches": len(X_validation),

        "features": X_train.shape[1],

        **validation_metrics,

        "macro_ece": calibration["macro_ece"],

        "macro_mce": calibration["macro_mce"],

        "top_label_ece": (
            calibration["top_label_ece"]
        ),

        "away_ece": (
            calibration["per_class"]["away"]["ece"]
        ),

        "draw_ece": (
            calibration["per_class"]["draw"]["ece"]
        ),

        "home_ece": (
            calibration["per_class"]["home"]["ece"]
        ),

        "train_accuracy": train_metrics["accuracy"],

        "train_log_loss": train_metrics["log_loss"],

        "accuracy_gap": (
            train_metrics["accuracy"]
            - validation_metrics["accuracy"]
        ),

        "log_loss_gap": (
            validation_metrics["log_loss"]
            - train_metrics["log_loss"]
        ),

        "correct_predictions": int(
            (predictions == y_true).sum()
        ),

        "draw_actual": draw_actual,

        "draw_predicted": draw_predicted,

        "draw_correct": draw_correct,

        "draw_recall": (
            draw_correct / draw_actual
            if draw_actual
            else 0.0
        ),

        "draw_precision": (
            draw_correct / draw_predicted
            if draw_predicted
            else 0.0
        ),

        "mean_draw_probability": float(
            probabilities[:, 1].mean()
        ),

        "actual_draw_rate": float(
            (y_true == 1).mean()
        ),

        "training_seconds": training_seconds,
    }

    details = {
        **row,

        "train_metrics": train_metrics,

        "validation_metrics": validation_metrics,

        "confusion_matrix": matrix.tolist(),

        "calibration_details": calibration,

        "classification_report": (
            validation_result["classification_report"]
        ),
    }

    prediction_frame = validation_metadata[
        [
            "match_id",
            "season",
            "date",
            "home_team",
            "away_team",
        ]
    ].copy()

    prediction_frame["scenario"] = scenario

    prediction_frame["model"] = model_name

    prediction_frame["target"] = y_true

    prediction_frame["prediction"] = predictions

    prediction_frame["prob_away"] = (
        probabilities[:, 0]
    )

    prediction_frame["prob_draw"] = (
        probabilities[:, 1]
    )

    prediction_frame["prob_home"] = (
        probabilities[:, 2]
    )

    return row, details, prediction_frame


# ==========================================================
# EXIBICAO DOS RESULTADOS
# ==========================================================

def print_candidate_result(row, details):

    print("\n" + "-" * 65)

    print("Cenario:", row["scenario"])

    print("Modelo:", row["model"])

    print("Treino:", row["train_matches"])

    print("Validacao:", row["validation_matches"])

    print("Features:", row["features"])

    print(
        "Acuracia:",
        f"{row['accuracy']:.2%}",
    )

    print(
        "Balanced Accuracy:",
        f"{row['balanced_accuracy']:.2%}",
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
        row["validation_matches"],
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
        "Tempo de treino:",
        f"{row['training_seconds']:.2f}s",
    )

    print("\nMatriz de confusao:")

    print(
        np.asarray(
            details["confusion_matrix"]
        )
    )


# ==========================================================
# EXPERIMENTO PRINCIPAL
# ==========================================================

def run_model_selection():

    start = time.perf_counter()

    print("=" * 65)

    print("PREDICTGOAL - SELECAO DO MODELO")

    print("=" * 65)

    print("\nTemporada de validacao: 2023-24")

    print("Cenarios:", len(SCENARIOS))

    print("Modelos por cenario: 3")

    print("Treinamentos planejados: 6")

    print("Teste final reservado: Sim")

    rows = []

    details = []

    prediction_frames = []

    for scenario in SCENARIOS:

        data = prepare_ml_data(
            use_warmup=(scenario == "warmup")
        )

        expected_train = (
            2280 if scenario == "warmup"
            else 2660
        )

        if len(data["X_train"]) != expected_train:

            raise ValueError(
                "Quantidade incorreta de treino."
            )

        if data["X_train"].shape[1] != 245:

            raise ValueError(
                "Quantidade incorreta de features."
            )

        baselines = create_baseline_models()

        models = {
            "dummy_prior": (
                baselines["dummy_prior"]
            ),

            "logistic_regression": (
                baselines["logistic_regression"]
            ),

            "random_forest_optimized": (
                create_candidate_model()
            ),
        }

        for model_name, model in models.items():

            row, detail, predictions = (
                evaluate_candidate(
                    model,
                    data,
                    scenario,
                    model_name,
                )
            )

            rows.append(row)

            details.append(detail)

            prediction_frames.append(
                predictions
            )

            print_candidate_result(
                row,
                detail,
            )

    results = pd.DataFrame(rows)

    if len(results) != 6:

        raise ValueError(
            "Quantidade incorreta de avaliacoes."
        )

    results = results.sort_values(
        [
            "log_loss",
            "brier_score",
            "macro_ece",
        ]
    ).reset_index(drop=True)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    if len(predictions) != 2280:

        raise ValueError(
            "Quantidade incorreta de previsoes."
        )

    if predictions.duplicated(
        subset=[
            "scenario",
            "model",
            "match_id",
        ]
    ).any():

        raise ValueError(
            "Previsoes duplicadas."
        )

    reference = predictions[
        (predictions["scenario"] == "normal")
        & (predictions["model"] == "dummy_prior")
    ].sort_values("match_id")

    for _, group in predictions.groupby(
        ["scenario", "model"]
    ):

        comparison = group.sort_values(
            "match_id"
        )

        if not np.array_equal(
            reference["match_id"].to_numpy(),
            comparison["match_id"].to_numpy(),
        ):

            raise ValueError(
                "Partidas avaliadas inconsistentes."
            )

        if not np.array_equal(
            reference["target"].to_numpy(),
            comparison["target"].to_numpy(),
        ):

            raise ValueError(
                "Resultados reais inconsistentes."
            )

    candidates = results[
        results["model"]
        == "random_forest_optimized"
    ].copy()

    elapsed = time.perf_counter() - start

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        REPORTS_DIR
        / "model_selection_summary.csv"
    )

    predictions_path = (
        REPORTS_DIR
        / "model_selection_predictions.csv"
    )

    report_path = (
        REPORTS_DIR
        / "model_selection_report.json"
    )

    results.to_csv(
        summary_path,
        index=False,
    )

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    report = {
        "validation_season": "2023-24",

        "validation_matches": 380,

        "completed_trainings": len(results),

        "total_predictions": len(predictions),

        "candidate_parameters": (
            FINAL_CANDIDATE_PARAMS
        ),

        "calibration": "original",

        "elapsed_seconds": elapsed,

        "best_overall": (
            results.iloc[0].to_dict()
        ),

        "best_random_forest": (
            candidates.iloc[0].to_dict()
        ),

        "summary": results.to_dict(
            orient="records"
        ),

        "details": details,

        "external_validation_used": True,

        "validation_previously_observed": True,

        "test_used": False,

        "final_model_selected": False,
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    columns = [
        "scenario",
        "model",
        "accuracy",
        "log_loss",
        "brier_score",
        "macro_ece",
        "f1_macro",
        "accuracy_gap",
        "draw_correct",
    ]

    print("\n" + "=" * 65)

    print("RANKING GERAL")

    print("=" * 65)

    print(
        results[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nRANKING RANDOM FOREST")

    print(
        candidates[columns]
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nMelhor modelo geral:",
        results.iloc[0]["model"],
    )

    print(
        "Melhor cenario Random Forest:",
        candidates.iloc[0]["scenario"],
    )

    print(
        "Treinamentos concluidos:",
        len(results),
    )

    print(
        "Previsoes armazenadas:",
        len(predictions),
    )

    print(
        "Tempo total:",
        f"{elapsed:.2f}s",
    )

    print(
        "Validacao externa utilizada: Sim"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "Modelo definitivo selecionado: Nao"
    )

    print("\nArquivos gerados:")

    for path in [
        summary_path,
        predictions_path,
        report_path,
    ]:

        print(
            path.name,
            "-",
            path.stat().st_size,
            "bytes",
        )

    print(
        "\nComparacao concluida com sucesso!"
    )

    return results


if __name__ == "__main__":

    run_model_selection()
