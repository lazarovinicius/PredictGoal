import argparse
import time

import pandas as pd

from threadpoolctl import threadpool_limits

from backend.experiments.v2.config import (
    DATASET_PATH,
    REPORTS_DIR,
    N_JOBS,
    METADATA_COLUMNS,
)

from backend.experiments.v2.data_service import (
    create_temporal_folds,
)

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)

from backend.experiments.v2.alternative_grid import (
    create_alternative_configurations,
)

from backend.experiments.v2.alternative_models import (
    create_alternative_model,
)

from backend.experiments.v2.alternative_checkpoints import (
    create_signature,
    load_checkpoint,
    save_checkpoint,
)

from backend.experiments.v2.run_benchmark import (
    predict_probabilities,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


V2_DATASET_PATH = (
    DATASET_PATH.parent / "ml_dataset_v2.csv"
)

FEATURE_CONFIGURATION = (
    "v1_plus_match_balance_and_poisson"
    "_and_team_strength_and_performance_trends"
)


def run_search(smoke=False):

    started = time.perf_counter()

    dataset = pd.read_csv(V2_DATASET_PATH)

    all_features = [
        column
        for column in dataset.columns
        if column not in METADATA_COLUMNS
    ]

    feature_configurations = (
        create_combined_configurations()
    )

    feature_columns = feature_configurations[
        FEATURE_CONFIGURATION
    ]

    if len(dataset) != 2660:
        raise ValueError("Dataset com tamanho incorreto.")

    if len(feature_columns) != 356:
        raise ValueError("Quantidade de features incorreta.")

    folds = create_temporal_folds(
        dataset,
        feature_columns,
    )

    configurations = create_alternative_configurations()

    signature = create_signature(
        V2_DATASET_PATH,
        feature_columns,
        configurations,
        [fold["season"] for fold in folds],
    )

    if smoke:

        configurations = {
            name: configurations[name]
            for name in (
                "et_v2_001",
                "cb_v2_001",
                "xgb_v2_001",
                "lgb_v2_001",
            )
        }

        folds = folds[:1]

    total = len(configurations) * len(folds)

    metrics_rows = []
    prediction_rows = []

    trained = 0
    recovered = 0
    completed = 0

    print("=" * 60)
    print("PREDICTGOAL - MODELOS ALTERNATIVOS")
    print("=" * 60)

    print("Modo teste:", smoke)
    print("Caracteristicas:", len(feature_columns))
    print("Configuracoes:", len(configurations))
    print("Treinamentos previstos:", total)

    for name, configuration in configurations.items():

        for fold in folds:

            season = fold["season"]

            checkpoint = load_checkpoint(
                name,
                season,
                signature,
            )

            if checkpoint is not None:

                metrics_rows.append(
                    checkpoint["metrics"]
                )

                prediction_rows.extend(
                    checkpoint["predictions"]
                )

                recovered += 1
                completed += 1

                print(
                    f"[{completed}/{total}] "
                    f"{name} | {season} | RECUPERADO",
                    flush=True,
                )

                continue

            fit_started = time.perf_counter()

            model = create_alternative_model(
                configuration
            )

            with threadpool_limits(limits=N_JOBS):

                model.fit(
                    fold["X_train"],
                    fold["y_train"],
                )

                probabilities = predict_probabilities(
                    model,
                    fold["X_validation"],
                )

                train_probabilities = predict_probabilities(
                    model,
                    fold["X_train"],
                )

            metrics = evaluate_predictions(
                fold["y_validation"],
                probabilities,
            )

            train_metrics = evaluate_predictions(
                fold["y_train"],
                train_probabilities,
            )

            elapsed = time.perf_counter() - fit_started

            record = {
                "configuration": name,
                "algorithm": configuration["algorithm"],
                "season": season,
                "accuracy": float(metrics["accuracy"]),
                "f1_macro": float(metrics["f1_macro"]),
                "log_loss": float(metrics["log_loss"]),
                "brier_score": float(metrics["brier_score"]),
                "draw_recall": float(metrics["draw_recall"]),
                "predicted_draws": int(
                    metrics["predicted_draws"]
                ),
                "correct_predictions": int(
                    metrics["correct_predictions"]
                ),
                "accuracy_gap": float(
                    train_metrics["accuracy"]
                    - metrics["accuracy"]
                ),
                "elapsed_seconds": elapsed,
            }

            validation = dataset.loc[
                fold["X_validation"].index
            ]

            predictions = []

            for i, (_, match) in enumerate(
                validation.iterrows()
            ):

                predictions.append({
                    "configuration": name,
                    "season": season,
                    "match_id": str(match["match_id"]),
                    "target": int(match["target"]),
                    "away_probability": float(
                        probabilities[i, 0]
                    ),
                    "draw_probability": float(
                        probabilities[i, 1]
                    ),
                    "home_probability": float(
                        probabilities[i, 2]
                    ),
                })

            save_checkpoint(
                name,
                season,
                signature,
                record,
                predictions,
            )

            metrics_rows.append(record)
            prediction_rows.extend(predictions)

            trained += 1
            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{name} | {season} | "
                f"ACC={metrics['accuracy']:.4f} | "
                f"LOSS={metrics['log_loss']:.6f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )

    results = pd.DataFrame(metrics_rows)
    predictions = pd.DataFrame(prediction_rows)

    ranking = results.groupby(
        ["configuration", "algorithm"],
        as_index=False,
    ).agg(
        accuracy=("accuracy", "mean"),
        f1_macro=("f1_macro", "mean"),
        log_loss=("log_loss", "mean"),
        brier_score=("brier_score", "mean"),
        draw_recall=("draw_recall", "mean"),
        predicted_draws=("predicted_draws", "sum"),
        correct_predictions=("correct_predictions", "sum"),
        accuracy_gap=("accuracy_gap", "mean"),
    )

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    if not smoke:

        REPORTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        results.to_csv(
            REPORTS_DIR / "alternative_search_folds.csv",
            index=False,
        )

        predictions.to_csv(
            REPORTS_DIR / "alternative_search_predictions.csv",
            index=False,
        )

        ranking.to_csv(
            REPORTS_DIR / "alternative_search_ranking.csv",
            index=False,
        )

    print("\nTOP 10 - LOG LOSS")

    print(
        ranking.head(10).to_string(index=False)
    )

    print("\nNovos treinamentos:", trained)
    print("Checkpoints recuperados:", recovered)
    print("Previsoes:", len(predictions))

    print(
        "Tempo total:",
        round(time.perf_counter() - started, 2),
        "segundos",
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    run_search(smoke=args.smoke)