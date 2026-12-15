import argparse
import time

import pandas as pd

from backend.experiments.v2.config import (
    DATASET_PATH,
    REPORTS_DIR,
    DEVELOPMENT_SEASONS,
    METADATA_COLUMNS,
)

from backend.experiments.v2.data_service import (
    create_temporal_folds,
)

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)

from backend.experiments.v2.hierarchical_models import (
    HIERARCHICAL_CANDIDATES,
)

from backend.experiments.v2.hierarchical_service import (
    train_hierarchical_models,
    predict_hierarchical_probabilities,
)

from backend.experiments.v2.hierarchical_checkpoints import (
    create_signature,
    load_checkpoint,
    save_checkpoint,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)

from backend.experiments.v2.draw_diagnostics import (
    diagnose_draws,
)


V2_DATASET_PATH = DATASET_PATH.parent / "ml_dataset_v2.csv"

FEATURE_CONFIGURATION = (
    "v1_plus_match_balance_and_poisson"
    "_and_team_strength_and_performance_trends"
)


def load_data():

    dataset = pd.read_csv(V2_DATASET_PATH)

    dataset["date"] = pd.to_datetime(
        dataset["date"],
        errors="raise",
    )

    dataset = dataset[
        dataset["season"].isin(DEVELOPMENT_SEASONS)
    ].copy()

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    configurations = create_combined_configurations()

    features = configurations[FEATURE_CONFIGURATION]

    if len(dataset) != 2660:
        raise ValueError("Quantidade incorreta de partidas.")

    if len(features) != 356:
        raise ValueError("Quantidade incorreta de features.")

    if dataset["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    if set(features).intersection(METADATA_COLUMNS):
        raise ValueError("Metadados encontrados nas features.")

    if not set(features).issubset(dataset.columns):
        raise ValueError("Features ausentes no dataset.")

    return dataset, features


def run_benchmark(smoke=False):

    started = time.perf_counter()

    dataset, features = load_data()

    folds = create_temporal_folds(dataset, features)

    signature = create_signature(
        V2_DATASET_PATH,
        features,
        list(HIERARCHICAL_CANDIDATES),
        [fold["season"] for fold in folds],
    )

    if smoke:
        folds = folds[:1]

    metrics_rows = []
    prediction_rows = []

    trained = 0
    recovered = 0

    total = len(HIERARCHICAL_CANDIDATES) * len(folds)

    print("=" * 60)
    print("PREDICTGOAL - BENCHMARK HIERARQUICO V2")
    print("=" * 60)

    print("Partidas:", len(dataset))
    print("Features:", len(features))
    print("Configuracoes:", len(HIERARCHICAL_CANDIDATES))
    print("Divisoes temporais:", len(folds))
    print("Avaliacoes:", total)

    for candidate in HIERARCHICAL_CANDIDATES:

        for fold in folds:

            season = fold["season"]

            checkpoint = load_checkpoint(
                candidate,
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

                print(
                    f"[{trained + recovered}/{total}] "
                    f"{candidate} | {season} | RECUPERADO"
                )

                continue

            fold_started = time.perf_counter()

            models = train_hierarchical_models(
                candidate,
                fold["X_train"],
                fold["y_train"],
            )

            probabilities = predict_hierarchical_probabilities(
                models,
                fold["X_validation"],
            )

            metrics = evaluate_predictions(
                fold["y_validation"],
                probabilities,
            )

            metrics.pop("confusion_matrix", None)

            diagnostics = diagnose_draws(
                fold["y_validation"],
                probabilities,
            )

            row = {
                "configuration": candidate,
                "season": season,
                **metrics,
                "draw_auc": diagnostics["draw_auc"],
                "draw_brier_score": diagnostics[
                    "draw_brier_score"
                ],
                "elapsed_seconds": (
                    time.perf_counter() - fold_started
                ),
            }

            validation = dataset.loc[
                fold["X_validation"].index
            ]

            predictions = []

            for match, probability in zip(
                validation.itertuples(index=False),
                probabilities,
                strict=True,
            ):

                predictions.append({
                    "configuration": candidate,
                    "season": season,
                    "match_id": match.match_id,
                    "target": int(match.target),
                    "away_probability": float(probability[0]),
                    "draw_probability": float(probability[1]),
                    "home_probability": float(probability[2]),
                })

            save_checkpoint(
                candidate,
                season,
                signature,
                row,
                predictions,
            )

            metrics_rows.append(row)
            prediction_rows.extend(predictions)

            trained += 1

            print(
                f"[{trained + recovered}/{total}] "
                f"{candidate} | {season} | "
                f"ACC={metrics['accuracy']:.4f} | "
                f"LOSS={metrics['log_loss']:.6f} | "
                f"AUC={diagnostics['draw_auc']:.6f} | "
                f"{row['elapsed_seconds']:.2f}s"
            )

    folds_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.DataFrame(prediction_rows)

    ranking_rows = []

    for candidate, group in predictions_df.groupby(
        "configuration"
    ):

        probabilities = group[[
            "away_probability",
            "draw_probability",
            "home_probability",
        ]].to_numpy()

        metrics = evaluate_predictions(
            group["target"],
            probabilities,
        )

        metrics.pop("confusion_matrix", None)

        diagnostics = diagnose_draws(
            group["target"],
            probabilities,
        )

        ranking_rows.append({
            "configuration": candidate,
            **metrics,
            "draw_auc": diagnostics["draw_auc"],
            "draw_brier_score": diagnostics[
                "draw_brier_score"
            ],
        })

    ranking = pd.DataFrame(ranking_rows)

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0, "rank", range(1, len(ranking) + 1)
    )

    if not smoke:

        REPORTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        folds_df.to_csv(
            REPORTS_DIR / "hierarchical_benchmark_folds.csv",
            index=False,
        )

        predictions_df.to_csv(
            REPORTS_DIR / "hierarchical_benchmark_predictions.csv",
            index=False,
        )

        ranking.to_csv(
            REPORTS_DIR / "hierarchical_benchmark_ranking.csv",
            index=False,
        )

    columns = [
        "rank",
        "configuration",
        "accuracy",
        "log_loss",
        "brier_score",
        "f1_macro",
        "draw_auc",
        "draw_recall",
        "predicted_draws",
    ]

    print("\nRANKING")
    print(ranking[columns].to_string(index=False))

    print("\nNovas avaliacoes:", trained)
    print("Avaliacoes recuperadas:", recovered)
    print("Novos treinamentos individuais:", trained * 2)
    print("Previsoes:", len(predictions_df))
    print("Tempo total:", round(time.perf_counter() - started, 2))

    if smoke:
        print("Smoke test concluido.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    run_benchmark(smoke=args.smoke)