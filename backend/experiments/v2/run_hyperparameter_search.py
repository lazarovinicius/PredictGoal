import time
import hashlib
import json
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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

from backend.experiments.v2.hyperparameter_grid import (
    create_parameter_configurations,
)

from backend.experiments.v2.candidate_models import (
    create_pipeline,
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


def run_search():

    start = time.perf_counter()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = REPORTS_DIR / "hyperparameter_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    dataset = pd.read_csv(OUTPUT_FILE)
    dataset["date"] = pd.to_datetime(dataset["date"])

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if len(dataset) != 2660:
        raise ValueError("Dataset incorreto.")

    if set(dataset["season"]) != set(DEVELOPMENT_SEASONS):
        raise ValueError("Temporadas incorretas.")

    columns = create_combined_configurations()[
        "v1_plus_match_balance_and_poisson"
        "_and_team_strength_and_performance_trends"
    ]

    configurations = create_parameter_configurations()
    folds = create_temporal_folds(dataset, columns)

    signature = hashlib.sha256(
        json.dumps({
            "dataset": hashlib.sha256(
                OUTPUT_FILE.read_bytes()
            ).hexdigest(),
            "features": columns,
            "parameters": configurations,
            "folds": [
                fold["season"] for fold in folds
            ],
        }, sort_keys=True).encode()
    ).hexdigest()

    records = []
    predictions = []

    total = len(configurations) * len(folds)
    completed = 0

    print("=" * 60)
    print("PREDICTGOAL - OTIMIZACAO V2")
    print("=" * 60)
    print("Configuracoes:", len(configurations))
    print("Features:", len(columns))
    print("Treinamentos:", total)

    for name, params in configurations.items():

        print()
        print("Configuracao:", name)
        print(params)

        for fold in folds:

            season = fold["season"]

            checkpoint = checkpoint_dir / (
                f"{name}_{season}.json"
            )

            if checkpoint.exists():

                saved = json.loads(
                    checkpoint.read_text(
                        encoding="utf-8"
                    )
                )

                if saved["signature"] != signature:
                    raise ValueError(
                        "Checkpoint incompatível."
                    )

                records.append(saved["metrics"])
                predictions.extend(saved["predictions"])

                completed += 1

                print(
                    f"[{completed}/{total}] "
                    f"{season} | Recuperado"
                )

                continue

            fit_start = time.perf_counter()

            model = create_pipeline(
                RandomForestClassifier(**params)
            )

            with threadpool_limits(limits=N_JOBS):

                model.fit(
                    fold["X_train"],
                    fold["y_train"],
                )

                probs = predict_probabilities(
                    model,
                    fold["X_validation"],
                )

                train_probs = predict_probabilities(
                    model,
                    fold["X_train"],
                )

            metrics = evaluate_predictions(
                fold["y_validation"],
                probs,
            )

            train_metrics = evaluate_predictions(
                fold["y_train"],
                train_probs,
            )

            elapsed = time.perf_counter() - fit_start

            record = {
                "configuration": name,
                "season": season,
                "max_depth": params["max_depth"],
                "min_samples_leaf": params["min_samples_leaf"],
                "max_features": params["max_features"],
                "class_weight": (
                    params["class_weight"] or "none"
                ),
                "accuracy": float(metrics["accuracy"]),
                "f1_macro": float(metrics["f1_macro"]),
                "log_loss": float(metrics["log_loss"]),
                "brier_score": float(metrics["brier_score"]),
                "draw_recall": float(metrics["draw_recall"]),
                "predicted_draws": int(
                    metrics["predicted_draws"]
                ),
                "actual_draws": int(
                    metrics["actual_draws"]
                ),
                "accuracy_gap": float(
                    train_metrics["accuracy"]
                    - metrics["accuracy"]
                ),
                "elapsed_seconds": elapsed,
            }

            validation_rows = dataset.loc[
                fold["X_validation"].index
            ]

            fold_predictions = []

            for match_id, target, probability in zip(
                validation_rows["match_id"],
                fold["y_validation"],
                probs,
                strict=True,
            ):

                fold_predictions.append({
                    "configuration": name,
                    "season": season,
                    "match_id": match_id,
                    "target": int(target),
                    "away_probability": float(probability[0]),
                    "draw_probability": float(probability[1]),
                    "home_probability": float(probability[2]),
                })

            temporary = checkpoint.with_suffix(".tmp")

            temporary.write_text(
                json.dumps({
                    "signature": signature,
                    "metrics": record,
                    "predictions": fold_predictions,
                }, allow_nan=False),
                encoding="utf-8",
            )

            temporary.replace(checkpoint)

            records.append(record)
            predictions.extend(fold_predictions)

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{season} | "
                f"Acc: {metrics['accuracy']:.4f} | "
                f"Loss: {metrics['log_loss']:.6f} | "
                f"Empates: {metrics['draw_recall']:.4f} | "
                f"{elapsed:.2f}s"
            )

    results = pd.DataFrame(records)

    results.to_csv(
        REPORTS_DIR / "hyperparameter_search_folds.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        REPORTS_DIR / "hyperparameter_search_predictions.csv",
        index=False,
    )

    ranking = results.groupby(
        [
            "configuration",
            "max_depth",
            "min_samples_leaf",
            "max_features",
            "class_weight",
        ],
        as_index=False,
    ).agg(
        folds=("season", "count"),
        accuracy=("accuracy", "mean"),
        f1_macro=("f1_macro", "mean"),
        log_loss=("log_loss", "mean"),
        brier_score=("brier_score", "mean"),
        draw_recall=("draw_recall", "mean"),
        predicted_draws=("predicted_draws", "sum"),
        actual_draws=("actual_draws", "sum"),
        accuracy_gap=("accuracy_gap", "mean"),
        elapsed_seconds=("elapsed_seconds", "sum"),
    )

    if len(ranking) != 72:
        raise ValueError("Ranking incompleto.")

    if not ranking["folds"].eq(4).all():
        raise ValueError("Divisoes incompletas.")

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0, "rank", range(1, len(ranking) + 1)
    )

    ranking.to_csv(
        REPORTS_DIR / "hyperparameter_search_ranking.csv",
        index=False,
    )

    display_columns = [
        "rank",
        "configuration",
        "max_depth",
        "min_samples_leaf",
        "max_features",
        "class_weight",
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
        "accuracy_gap",
    ]

    print()
    print("=" * 60)
    print("TOP 15 - MELHOR LOG LOSS")
    print("=" * 60)

    print(
        ranking[display_columns].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print()
    print("=" * 60)
    print("TOP 5 - MELHOR ACURACIA")
    print("=" * 60)

    print(
        ranking.sort_values(
            "accuracy", ascending=False
        )[display_columns].head(5).to_string(
            index=False
        )
    )

    print()
    print("=" * 60)
    print("TOP 5 - PREVISAO DE EMPATES")
    print("=" * 60)

    print(
        ranking.sort_values(
            "draw_recall", ascending=False
        )[display_columns].head(5).to_string(
            index=False
        )
    )

    print()
    print("Treinamentos concluidos:", completed)
    print("Previsoes registradas:", len(predictions))
    print(f"Tempo da execucao: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    run_search()