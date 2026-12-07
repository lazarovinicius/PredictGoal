import argparse
import json
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from backend.ml.config import (
    RANDOM_FOREST_PARAMS,
    REPORTS_DIR,
)

from backend.ml.baseline import (
    create_baseline_models,
)

from backend.ml.preprocessing import (
    create_model_pipeline,
)

from backend.ml.metrics import (
    evaluate_model,
)

from backend.ml.temporal_validation import (
    prepare_temporal_folds,
)


# ==========================================================
# CRIACAO DOS MODELOS
# ==========================================================

def create_cv_models():

    baselines = create_baseline_models()

    normal_params = dict(
        RANDOM_FOREST_PARAMS
    )

    balanced_params = dict(
        RANDOM_FOREST_PARAMS
    )

    balanced_params["class_weight"] = (
        "balanced"
    )

    return {
        "dummy_prior": baselines[
            "dummy_prior"
        ],

        "logistic_regression": baselines[
            "logistic_regression"
        ],

        "random_forest": create_model_pipeline(
            RandomForestClassifier(
                **normal_params
            ),
            scale=False,
        ),

        "random_forest_balanced": create_model_pipeline(
            RandomForestClassifier(
                **balanced_params
            ),
            scale=False,
        ),
    }


# ==========================================================
# AVALIACAO DE UM MODELO EM UM FOLD
# ==========================================================

def evaluate_fold_model(
    model_name,
    model,
    fold,
):

    X_train = fold["X_train"]
    y_train = fold["y_train"]

    X_validation = fold["X_validation"]
    y_validation = fold["y_validation"]

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    training_seconds = (
        time.perf_counter() - start
    )

    train_evaluation = evaluate_model(
        model,
        X_train,
        y_train,
    )

    validation_evaluation = evaluate_model(
        model,
        X_validation,
        y_validation,
    )

    train_metrics = train_evaluation[
        "metrics"
    ]

    validation_metrics = validation_evaluation[
        "metrics"
    ]

    matrix = np.asarray(
        validation_evaluation[
            "confusion_matrix"
        ],
        dtype=int,
    )

    if matrix.shape != (3, 3):

        raise ValueError(
            "Matriz de confusao invalida."
        )

    if matrix.sum() != len(y_validation):

        raise ValueError(
            "Quantidade incorreta de previsoes."
        )

    # Classes:
    # 0 = visitante
    # 1 = empate
    # 2 = mandante

    draw_actual = int(
        matrix[1, :].sum()
    )

    draw_predicted = int(
        matrix[:, 1].sum()
    )

    draw_correct = int(
        matrix[1, 1]
    )

    draw_recall = (
        draw_correct / draw_actual
        if draw_actual > 0
        else 0.0
    )

    draw_precision = (
        draw_correct / draw_predicted
        if draw_predicted > 0
        else 0.0
    )

    probabilities = model.predict_proba(
        X_validation
    )

    classes = list(model.classes_)

    draw_index = classes.index(1)

    mean_draw_probability = float(
        probabilities[:, draw_index].mean()
    )

    row = {
        "model": model_name,

        "fold": fold["fold"],

        "scenario": (
            "warmup"
            if fold["use_warmup"]
            else "normal"
        ),

        "validation_season": (
            fold["validation_season"]
        ),

        "train_matches": len(X_train),

        "validation_matches": len(X_validation),

        **validation_metrics,

        "train_accuracy": (
            train_metrics["accuracy"]
        ),

        "train_log_loss": (
            train_metrics["log_loss"]
        ),

        "accuracy_gap": (
            train_metrics["accuracy"]
            - validation_metrics["accuracy"]
        ),

        "log_loss_gap": (
            validation_metrics["log_loss"]
            - train_metrics["log_loss"]
        ),

        "draw_actual": draw_actual,

        "draw_predicted": draw_predicted,

        "draw_correct": draw_correct,

        "draw_recall": draw_recall,

        "draw_precision": draw_precision,

        "mean_draw_probability": (
            mean_draw_probability
        ),

        "actual_draw_rate": (
            draw_actual / len(y_validation)
        ),

        "training_seconds": training_seconds,
    }

    return row, matrix.tolist()


# ==========================================================
# RESUMO DOS RESULTADOS
# ==========================================================

def summarize_results(results):

    rows = []

    for model_name, group in results.groupby(
        "model"
    ):

        if len(group) != 4:

            raise ValueError(
                "Modelo sem os quatro folds."
            )

        total_draws = int(
            group["draw_actual"].sum()
        )

        total_correct = int(
            group["draw_correct"].sum()
        )

        total_predicted = int(
            group["draw_predicted"].sum()
        )

        rows.append(
            {
                "model": model_name,

                "folds": len(group),

                "accuracy_mean": float(
                    group["accuracy"].mean()
                ),

                "accuracy_std": float(
                    group["accuracy"].std(ddof=0)
                ),

                "balanced_accuracy_mean": float(
                    group["balanced_accuracy"].mean()
                ),

                "f1_macro_mean": float(
                    group["f1_macro"].mean()
                ),

                "log_loss_mean": float(
                    group["log_loss"].mean()
                ),

                "log_loss_std": float(
                    group["log_loss"].std(ddof=0)
                ),

                "brier_score_mean": float(
                    group["brier_score"].mean()
                ),

                "accuracy_gap_mean": float(
                    group["accuracy_gap"].mean()
                ),

                "log_loss_gap_mean": float(
                    group["log_loss_gap"].mean()
                ),

                "draw_actual_total": total_draws,

                "draw_correct_total": total_correct,

                "draw_predicted_total": total_predicted,

                "draw_recall": (
                    total_correct / total_draws
                    if total_draws
                    else 0.0
                ),

                "draw_precision": (
                    total_correct / total_predicted
                    if total_predicted
                    else 0.0
                ),

                "mean_draw_probability": float(
                    group["mean_draw_probability"].mean()
                ),

                "actual_draw_rate": float(
                    group["actual_draw_rate"].mean()
                ),

                "training_seconds_total": float(
                    group["training_seconds"].sum()
                ),
            }
        )

    summary = pd.DataFrame(rows)

    return summary.sort_values(
        ["log_loss_mean", "brier_score_mean"]
    ).reset_index(drop=True)


# ==========================================================
# EXECUCAO DA VALIDACAO CRUZADA
# ==========================================================

def run_cross_validation(
    use_warmup=False,
):

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    folds = prepare_temporal_folds(
        use_warmup=use_warmup
    )

    results = []

    confusion_matrices = []

    total_start = time.perf_counter()

    print("=" * 65)

    print(
        "PREDICTGOAL - VALIDACAO CRUZADA TEMPORAL"
    )

    print("=" * 65)

    print("\nCenario:", scenario)

    print("Folds:", len(folds))

    print("Modelos por fold: 4")

    print("Total de treinamentos: 16")

    print("Teste final reservado: Sim")

    for fold in folds:

        print("\n" + "=" * 65)

        print(
            f"FOLD {fold['fold']} - "
            f"{fold['validation_season']}"
        )

        print("=" * 65)

        print(
            "Partidas de treino:",
            len(fold["X_train"]),
        )

        print(
            "Partidas de validacao:",
            len(fold["X_validation"]),
        )

        # Cada fold recebe modelos novos.
        # Nenhum pre-processador e reaproveitado.

        models = create_cv_models()

        for model_name, model in models.items():

            row, matrix = evaluate_fold_model(
                model_name,
                model,
                fold,
            )

            results.append(row)

            confusion_matrices.append(
                {
                    "model": model_name,

                    "fold": fold["fold"],

                    "validation_season": (
                        fold["validation_season"]
                    ),

                    "matrix": matrix,
                }
            )

            print("\nModelo:", model_name)

            print(
                f"Acuracia: "
                f"{row['accuracy'] * 100:.2f}%"
            )

            print(
                f"F1 Macro: "
                f"{row['f1_macro'] * 100:.2f}%"
            )

            print(
                f"Log Loss: "
                f"{row['log_loss']:.6f}"
            )

            print(
                f"Brier Score: "
                f"{row['brier_score']:.6f}"
            )

            print(
                f"Empates corretos: "
                f"{row['draw_correct']}/"
                f"{row['draw_actual']}"
            )

            print(
                f"Empates previstos: "
                f"{row['draw_predicted']}"
            )

            print(
                f"Diferenca treino-validacao: "
                f"{row['accuracy_gap'] * 100:.2f} p.p."
            )

            print(
                f"Tempo de treino: "
                f"{row['training_seconds']:.4f}s"
            )

    results_df = pd.DataFrame(results)

    if len(results_df) != 16:

        raise ValueError(
            "Quantidade incorreta de experimentos."
        )

    summary = summarize_results(
        results_df
    )

    print("\n" + "=" * 65)

    print("RESUMO DA VALIDACAO CRUZADA")

    print("=" * 65)

    summary_columns = [
        "model",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "f1_macro_mean",
        "log_loss_mean",
        "log_loss_std",
        "brier_score_mean",
        "accuracy_gap_mean",
    ]

    print(
        summary[summary_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)

    print("ANALISE DOS EMPATES")

    print("=" * 65)

    draw_columns = [
        "model",
        "draw_actual_total",
        "draw_predicted_total",
        "draw_correct_total",
        "draw_recall",
        "draw_precision",
        "mean_draw_probability",
        "actual_draw_rate",
    ]

    print(
        summary[draw_columns]
        .round(6)
        .to_string(index=False)
    )

    total_seconds = (
        time.perf_counter() - total_start
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = (
        REPORTS_DIR
        / f"cv_folds_{scenario}.csv"
    )

    summary_path = (
        REPORTS_DIR
        / f"cv_summary_{scenario}.csv"
    )

    report_path = (
        REPORTS_DIR
        / f"cv_report_{scenario}.json"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    report = {
        "scenario": scenario,

        "folds": len(folds),

        "experiments": len(results_df),

        "validation_matches_per_model": 1520,

        "total_seconds": total_seconds,

        "best_model_by_log_loss": (
            summary.iloc[0]["model"]
        ),

        "summary": summary.to_dict(
            orient="records"
        ),

        "results": results_df.to_dict(
            orient="records"
        ),

        "confusion_matrices": (
            confusion_matrices
        ),

        "external_validation_used": False,

        "test_used": False,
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

    print("\n" + "=" * 65)

    print("RESULTADO FINAL")

    print("=" * 65)

    print(
        "Melhor modelo por Log Loss:",
        summary.iloc[0]["model"],
    )

    print(
        f"Tempo total: "
        f"{total_seconds:.2f}s"
    )

    print("\nRelatorios gerados:")

    print(results_path)

    print(summary_path)

    print(report_path)

    print(
        "\nValidacao externa utilizada: Nao"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "\nValidacao cruzada concluida com sucesso!"
    )

    return summary


# ==========================================================
# EXECUCAO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validacao cruzada temporal do PredictGoal"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    args = parser.parse_args()

    run_cross_validation(
        use_warmup=args.warmup
    )


if __name__ == "__main__":
    main()
