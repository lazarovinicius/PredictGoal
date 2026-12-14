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

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)

from backend.experiments.v2.correlation_selector import (
    CORRELATION_THRESHOLDS,
    select_features_by_correlation,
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


def run_correlation_benchmark():

    start = time.perf_counter()

    dataset = pd.read_csv(OUTPUT_FILE)
    dataset["date"] = pd.to_datetime(dataset["date"])

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if len(dataset) != 2660:
        raise ValueError("Dataset incorreto.")

    if set(dataset["season"]) != set(DEVELOPMENT_SEASONS):
        raise ValueError("Temporadas incorretas.")

    configurations = create_combined_configurations()

    columns = configurations[
        "v1_plus_match_balance_and_poisson"
        "_and_team_strength_and_performance_trends"
    ]

    folds = create_temporal_folds(dataset, columns)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    selections = []
    predictions = []

    total = len(CORRELATION_THRESHOLDS) * len(folds)
    completed = 0

    print("=" * 60)
    print("PREDICTGOAL - BENCHMARK DE CORRELACAO")
    print("=" * 60)
    print("Features iniciais:", len(columns))
    print("Treinamentos:", total)

    for threshold in CORRELATION_THRESHOLDS:

        name = (
            "no_reduction"
            if threshold is None
            else f"correlation_{threshold:.2f}"
        )

        print()
        print("Configuracao:", name)

        for fold in folds:

            fit_start = time.perf_counter()

            selected, removed = (
                select_features_by_correlation(
                    fold["X_train"],
                    threshold,
                )
            )

            X_train = fold["X_train"][selected]
            X_validation = fold["X_validation"][selected]

            model = create_candidate_models()[
                "random_forest_v1"
            ]

            with threadpool_limits(limits=N_JOBS):

                model.fit(
                    X_train,
                    fold["y_train"],
                )

                probabilities = predict_probabilities(
                    model, X_validation
                )

                train_probabilities = predict_probabilities(
                    model, X_train
                )

            metrics = evaluate_predictions(
                fold["y_validation"],
                probabilities,
            )

            train_metrics = evaluate_predictions(
                fold["y_train"],
                train_probabilities,
            )

            elapsed = time.perf_counter() - fit_start

            records.append({
                "configuration": name,
                "season": fold["season"],
                "features": len(selected),
                "removed_features": len(removed),
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "draw_recall": metrics["draw_recall"],
                "accuracy_gap": (
                    train_metrics["accuracy"]
                    - metrics["accuracy"]
                ),
                "elapsed_seconds": elapsed,
            })

            for feature in columns:

                selections.append({
                    "configuration": name,
                    "season": fold["season"],
                    "feature": feature,
                    "selected": feature in selected,
                })

            validation_rows = dataset.loc[
                X_validation.index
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
                f"Features: {len(selected)} | "
                f"Acc: {metrics['accuracy']:.4f} | "
                f"Loss: {metrics['log_loss']:.6f} | "
                f"{elapsed:.2f}s"
            )

            pd.DataFrame(records).to_csv(
                REPORTS_DIR / "correlation_benchmark_folds.csv",
                index=False,
            )

            pd.DataFrame(selections).to_csv(
                REPORTS_DIR / "correlation_benchmark_selections.csv",
                index=False,
            )

            pd.DataFrame(predictions).to_csv(
                REPORTS_DIR / "correlation_benchmark_predictions.csv",
                index=False,
            )

    results = pd.DataFrame(records)

    ranking = results.groupby(
        "configuration",
        as_index=False,
    ).agg(
        folds=("season", "count"),
        features_mean=("features", "mean"),
        features_min=("features", "min"),
        features_max=("features", "max"),
        accuracy=("accuracy", "mean"),
        f1_macro=("f1_macro", "mean"),
        log_loss=("log_loss", "mean"),
        brier_score=("brier_score", "mean"),
        draw_recall=("draw_recall", "mean"),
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
        REPORTS_DIR / "correlation_benchmark_ranking.csv",
        index=False,
    )

    print()
    print("=" * 60)
    print("RANKING FINAL")
    print("=" * 60)

    print(ranking[[
        "rank",
        "configuration",
        "features_mean",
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
    print("Treinamentos concluidos:", completed)
    print(f"Tempo total: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    run_correlation_benchmark()