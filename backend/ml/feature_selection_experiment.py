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

from backend.ml.feature_selection import (
    CORRELATION_THRESHOLDS,
    create_selection_pipeline,
)

from backend.ml.temporal_validation import (
    prepare_temporal_folds,
)

from backend.ml.metrics import (
    evaluate_model,
)


# ==========================================================
# CONFIGURACAO DO MODELO
# ==========================================================

OPTIMIZED_PARAMS = {
    **RANDOM_FOREST_PARAMS,

    "max_depth": 4,
    "min_samples_leaf": 20,
    "max_features": 0.3,
    "class_weight": None,
}


METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "log_loss",
    "brier_score",
)


def get_strategy_name(threshold):

    if threshold is None:
        return "complete"

    return (
        f"correlation_{threshold:.2f}"
    )


def create_experiment_model(threshold):

    classifier = RandomForestClassifier(
        **OPTIMIZED_PARAMS
    )

    return create_selection_pipeline(
        model=classifier,
        threshold=threshold,
        scale=False,
    )


# ==========================================================
# AVALIACAO INDIVIDUAL DO FOLD
# ==========================================================

def evaluate_selection_fold(
    fold,
    threshold,
    fold_number,
    scenario,
):

    X_train = fold["X_train"]
    y_train = fold["y_train"]

    X_validation = fold["X_validation"]
    y_validation = fold["y_validation"]

    model = create_experiment_model(
        threshold
    )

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

    selector = model.named_steps[
        "selector"
    ]

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    selection_report = (
        selector.get_selection_report()
    )

    selected_features = list(
        selector.selected_features_
    )

    X_selected = selector.transform(
        X_validation
    )

    transformed = preprocessor.transform(
        X_selected
    )

    if list(X_selected.columns) != selected_features:
        raise ValueError(
            "Colunas selecionadas inconsistentes."
        )

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Valores invalidos apos preprocessing."
        )

    if len(transformed) != len(X_validation):
        raise ValueError(
            "Quantidade de partidas alterada."
        )

    matrix = np.asarray(
        validation_evaluation[
            "confusion_matrix"
        ],
        dtype=int,
    )

    train_metrics = train_evaluation[
        "metrics"
    ]

    validation_metrics = (
        validation_evaluation["metrics"]
    )

    row = {
        "scenario": scenario,

        "strategy": get_strategy_name(
            threshold
        ),

        "threshold": (
            "none"
            if threshold is None
            else str(threshold)
        ),

        "fold": fold_number,

        "validation_season": str(
            fold["validation_metadata"]
            ["season"].iloc[0]
        ),

        "train_matches": len(X_train),

        "validation_matches": len(
            X_validation
        ),

        "original_features": (
            X_train.shape[1]
        ),

        "selected_features": (
            len(selected_features)
        ),

        "removed_features": (
            len(selector.removed_features_)
        ),

        "transformed_features": (
            transformed.shape[1]
        ),

        "reduction_percentage": (
            selection_report[
                "reduction_percentage"
            ]
        ),

        "training_seconds": (
            training_seconds
        ),

        "train_accuracy": (
            train_metrics["accuracy"]
        ),

        "accuracy_gap": (
            train_metrics["accuracy"]
            - validation_metrics["accuracy"]
        ),

        "draw_correct": int(
            matrix[1, 1]
        ),

        "draw_actual": int(
            matrix[1, :].sum()
        ),

        "draw_predicted": int(
            matrix[:, 1].sum()
        ),

        "correct_predictions": int(
            np.trace(matrix)
        ),
    }

    for metric in METRIC_NAMES:

        row[metric] = float(
            validation_metrics[metric]
        )

    details = {
        "scenario": scenario,

        "strategy": row["strategy"],

        "fold": fold_number,

        "validation_season": (
            row["validation_season"]
        ),

        "selection": selection_report,

        "train_metrics": train_metrics,

        "validation_metrics": (
            validation_metrics
        ),

        "confusion_matrix": (
            matrix.tolist()
        ),
    }

    return row, details


# ==========================================================
# RESUMO DOS RESULTADOS
# ==========================================================

def summarize_experiments(results):

    rows = []

    groups = results.groupby(
        ["scenario", "strategy"],
        sort=False,
    )

    for (scenario, strategy), group in groups:

        row = {
            "scenario": scenario,

            "strategy": strategy,

            "threshold": str(
                group["threshold"].iloc[0]
            ),

            "folds": len(group),

            "validation_matches": int(
                group[
                    "validation_matches"
                ].sum()
            ),

            "selected_features_mean": float(
                group[
                    "selected_features"
                ].mean()
            ),

            "selected_features_min": int(
                group[
                    "selected_features"
                ].min()
            ),

            "selected_features_max": int(
                group[
                    "selected_features"
                ].max()
            ),

            "transformed_features_mean": float(
                group[
                    "transformed_features"
                ].mean()
            ),

            "reduction_percentage_mean": float(
                group[
                    "reduction_percentage"
                ].mean()
            ),

            "train_accuracy_mean": float(
                group[
                    "train_accuracy"
                ].mean()
            ),

            "accuracy_gap_mean": float(
                group[
                    "accuracy_gap"
                ].mean()
            ),

            "draw_correct_total": int(
                group["draw_correct"].sum()
            ),

            "draw_actual_total": int(
                group["draw_actual"].sum()
            ),

            "draw_predicted_total": int(
                group["draw_predicted"].sum()
            ),

            "correct_predictions_total": int(
                group[
                    "correct_predictions"
                ].sum()
            ),

            "training_seconds_total": float(
                group[
                    "training_seconds"
                ].sum()
            ),
        }

        for metric in METRIC_NAMES:

            row[f"{metric}_mean"] = float(
                group[metric].mean()
            )

            row[f"{metric}_std"] = float(
                group[metric].std(ddof=0)
            )

        row["draw_recall"] = (
            row["draw_correct_total"]
            / row["draw_actual_total"]
            if row["draw_actual_total"] > 0
            else 0.0
        )

        rows.append(row)

    summary = pd.DataFrame(rows)

    return summary.sort_values(
        [
            "log_loss_mean",
            "brier_score_mean",
        ]
    ).reset_index(drop=True)


# ==========================================================
# SALVAMENTO DOS RELATORIOS
# ==========================================================

def save_experiment_reports(
    rows,
    details,
    scenario,
    elapsed,
    quick,
):

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        f"{scenario}_quick"
        if quick
        else scenario
    )

    results = pd.DataFrame(rows)

    summary = summarize_experiments(
        results
    )

    folds_path = (
        REPORTS_DIR
        / f"selection_folds_{suffix}.csv"
    )

    summary_path = (
        REPORTS_DIR
        / f"selection_summary_{suffix}.csv"
    )

    report_path = (
        REPORTS_DIR
        / f"selection_report_{suffix}.json"
    )

    results.to_csv(
        folds_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    report = {
        "scenario": scenario,

        "quick_mode": quick,

        "parameters": OPTIMIZED_PARAMS,

        "strategies": len(summary),

        "completed_trainings": len(results),

        "elapsed_seconds": elapsed,

        "best_strategy": (
            summary.iloc[0].to_dict()
        ),

        "summary": summary.to_dict(
            orient="records"
        ),

        "fold_details": details,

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

    return summary


# ==========================================================
# EXECUCAO DOS EXPERIMENTOS
# ==========================================================

def run_experiments(
    use_warmup=False,
    quick=False,
):

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    thresholds = (
        (None, 0.95)
        if quick
        else CORRELATION_THRESHOLDS
    )

    folds = prepare_temporal_folds(
        use_warmup=use_warmup
    )

    total_trainings = (
        len(thresholds) * len(folds)
    )

    rows = []
    details = []

    start = time.perf_counter()

    print("=" * 65)

    print(
        "PREDICTGOAL - EXPERIMENTOS DE SELECAO"
    )

    print("=" * 65)

    print("\nCenario:", scenario)

    print("Modo rapido:", quick)

    print(
        "Estrategias:",
        len(thresholds),
    )

    print(
        "Total de treinamentos:",
        total_trainings,
    )

    print("Teste final reservado: Sim")

    for threshold in thresholds:

        strategy = get_strategy_name(
            threshold
        )

        print("\n" + "-" * 65)

        print("Estrategia:", strategy)

        for index, fold in enumerate(
            folds,
            start=1,
        ):

            row, detail = (
                evaluate_selection_fold(
                    fold=fold,
                    threshold=threshold,
                    fold_number=index,
                    scenario=scenario,
                )
            )

            rows.append(row)

            details.append(detail)

            print(
                f"[{len(rows)}/{total_trainings}] "
                f"Fold {index} | "
                f"Features: "
                f"{row['selected_features']} | "
                f"Accuracy: "
                f"{row['accuracy'] * 100:.2f}% | "
                f"Log Loss: "
                f"{row['log_loss']:.6f}"
            )

        current_results = pd.DataFrame(
            rows
        )

        current_summary = (
            summarize_experiments(
                current_results
            )
        )

        strategy_result = (
            current_summary[
                current_summary["strategy"]
                == strategy
            ].iloc[0]
        )

        print(
            "\nCaracteristicas medias:",
            round(
                strategy_result[
                    "selected_features_mean"
                ],
                2,
            ),
        )

        print(
            "Reducao media:",
            round(
                strategy_result[
                    "reduction_percentage_mean"
                ],
                2,
            ),
            "%",
        )

        print(
            "Log Loss media:",
            round(
                strategy_result[
                    "log_loss_mean"
                ],
                6,
            ),
        )

        print(
            "Empates corretos:",
            strategy_result[
                "draw_correct_total"
            ],
            "/",
            strategy_result[
                "draw_actual_total"
            ],
        )

    if len(rows) != total_trainings:

        raise ValueError(
            "Quantidade incorreta de treinamentos."
        )

    elapsed = (
        time.perf_counter() - start
    )

    summary = save_experiment_reports(
        rows=rows,
        details=details,
        scenario=scenario,
        elapsed=elapsed,
        quick=quick,
    )

    print("\n" + "=" * 65)

    print("RANKING DAS ESTRATEGIAS")

    print("=" * 65)

    columns = [
        "strategy",
        "selected_features_mean",
        "reduction_percentage_mean",
        "accuracy_mean",
        "log_loss_mean",
        "brier_score_mean",
        "f1_macro_mean",
        "draw_correct_total",
        "accuracy_gap_mean",
    ]

    print(
        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nMelhor estrategia:",
        summary.iloc[0]["strategy"],
    )

    print(
        "Treinamentos concluidos:",
        len(rows),
    )

    print(
        f"Tempo total: {elapsed:.2f}s"
    )

    print(
        "Validacao externa utilizada: Nao"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "\nExperimentos concluidos com sucesso!"
    )

    return summary


# ==========================================================
# INTERFACE DE LINHA DE COMANDO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Experimentos de selecao "
            "de caracteristicas"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    run_experiments(
        use_warmup=args.warmup,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
