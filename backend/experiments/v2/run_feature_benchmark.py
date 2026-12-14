import time

import pandas as pd

from threadpoolctl import threadpool_limits

from backend.experiments.v2.config import (
    REPORTS_DIR,
    N_JOBS,
    DEVELOPMENT_SEASONS,
)

from backend.experiments.v2.build_dataset import (
    OUTPUT_FILE,
)

from backend.experiments.v2.feature_groups import (
    create_feature_configurations,
)

from backend.experiments.v2.candidate_models import (
    create_candidate_models,
)

from backend.experiments.v2.data_service import (
    create_temporal_folds,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)

from backend.experiments.v2.run_benchmark import (
    predict_probabilities,
)

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)

def run_feature_benchmark(combined=False):

    start = time.perf_counter()

    dataset = pd.read_csv(OUTPUT_FILE)

    dataset["date"] = pd.to_datetime(
        dataset["date"]
    )

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if len(dataset) != 2660:
        raise ValueError("Dataset incorreto.")

    if set(dataset["season"]) != set(DEVELOPMENT_SEASONS):
        raise ValueError("Temporadas incorretas.")

    if combined:
        configurations = create_combined_configurations()
        report_prefix = "combination_benchmark"
    else:
        configurations = create_feature_configurations()
        report_prefix = "feature_benchmark"

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []
    predictions = []

    total = len(configurations) * 4
    completed = 0

    print("=" * 60)
    print("PREDICTGOAL - BENCHMARK DE FEATURES V2")
    print("=" * 60)
    print(f"Configuracoes: {len(configurations)}")
    print(f"Treinamentos: {total}")
    print()

    for name, columns in configurations.items():

        folds = create_temporal_folds(
            dataset,
            columns,
        )

        print()
        print(f"Configuracao: {name}")
        print(f"Features: {len(columns)}")

        for fold in folds:

            model = create_candidate_models()[
                "random_forest_v1"
            ]

            fit_start = time.perf_counter()

            with threadpool_limits(limits=N_JOBS):

                model.fit(
                    fold["X_train"],
                    fold["y_train"],
                )

                train_probabilities = predict_probabilities(
                    model,
                    fold["X_train"],
                )

                probabilities = predict_probabilities(
                    model,
                    fold["X_validation"],
                )

            train_metrics = evaluate_predictions(
                fold["y_train"],
                train_probabilities,
            )

            metrics = evaluate_predictions(
                fold["y_validation"],
                probabilities,
            )

            elapsed = time.perf_counter() - fit_start

            records.append({
                "configuration": name,
                "season": fold["season"],
                "features": len(columns),
                "train_matches": fold["train_matches"],
                "validation_matches":
                    fold["validation_matches"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy":
                    metrics["balanced_accuracy"],
                "f1_macro": metrics["f1_macro"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "draw_recall": metrics["draw_recall"],
                "predicted_draws":
                    metrics["predicted_draws"],
                "actual_draws": metrics["actual_draws"],
                "correct_predictions":
                    metrics["correct_predictions"],
                "train_accuracy":
                    train_metrics["accuracy"],
                "accuracy_gap":
                    train_metrics["accuracy"]
                    - metrics["accuracy"],
                "elapsed_seconds": elapsed,
            })

            validation_rows = dataset.loc[
                fold["X_validation"].index
            ]

            for match_id, target, probs in zip(
                validation_rows["match_id"],
                fold["y_validation"],
                probabilities,
                strict=True,
            ):
                predictions.append({
                    "configuration": name,
                    "season": fold["season"],
                    "match_id": match_id,
                    "target": int(target),
                    "away_probability": probs[0],
                    "draw_probability": probs[1],
                    "home_probability": probs[2],
                })

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{fold['season']} | "
                f"Acc: {metrics['accuracy']:.4f} | "
                f"Loss: {metrics['log_loss']:.6f} | "
                f"{elapsed:.2f}s"
            )

            pd.DataFrame(records).to_csv(
                REPORTS_DIR / f"{report_prefix}_folds.csv",
                index=False,
            )

            pd.DataFrame(predictions).to_csv(
                REPORTS_DIR / f"{report_prefix}_predictions.csv",
                index=False,
            )

    results = pd.DataFrame(records)

    ranking = results.groupby(
        "configuration",
        as_index=False,
    ).agg(
        features=("features", "first"),
        folds=("season", "count"),
        accuracy=("accuracy", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        f1_macro=("f1_macro", "mean"),
        log_loss=("log_loss", "mean"),
        brier_score=("brier_score", "mean"),
        draw_recall=("draw_recall", "mean"),
        predicted_draws=("predicted_draws", "sum"),
        actual_draws=("actual_draws", "sum"),
        correct_predictions=("correct_predictions", "sum"),
        accuracy_gap=("accuracy_gap", "mean"),
        elapsed_seconds=("elapsed_seconds", "sum"),
    )

    if not ranking["folds"].eq(4).all():
        raise ValueError("Benchmark incompleto.")

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0, "rank", range(1, len(ranking) + 1)
    )

    ranking.to_csv(
        REPORTS_DIR / f"{report_prefix}_ranking.csv",
        index=False,
    )

    print()
    print("=" * 60)
    print("RANKING FINAL")
    print("=" * 60)

    print(ranking[[
        "rank",
        "configuration",
        "features",
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
        "accuracy_gap",
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    ))

    print()
    print(f"Treinamentos concluidos: {completed}")
    print(f"Tempo total: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--combined",
        action="store_true",
        help="Executa o benchmark de combinacoes.",
    )

    args = parser.parse_args()

    run_feature_benchmark(
        combined=args.combined
    )