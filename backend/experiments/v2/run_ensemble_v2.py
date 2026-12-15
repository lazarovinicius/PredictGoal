import time

import numpy as np
import pandas as pd

from backend.experiments.v2.config import (
    REPORTS_DIR,
)

from backend.experiments.v2.ensemble_v2_data import (
    load_predictions,
)

from backend.experiments.v2.ensemble_v2_candidates import (
    BASELINE_WEIGHTS,
)

from backend.experiments.v2.ensemble_service import (
    combine_probabilities,
    PROBABILITY_COLUMNS,
)

from backend.experiments.v2.ensemble_v2_weights import (
    WEIGHT_STRATEGIES,
    create_equal_weights,
    optimize_weights,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


def run_benchmark():

    started = time.perf_counter()

    metadata, probabilities = load_predictions()

    seasons = sorted(metadata["season"].unique())

    strategies = [
        "baseline_hybrid",
        "equal_weights",
        *WEIGHT_STRATEGIES,
    ]

    fold_rows = []
    prediction_frames = []
    weight_rows = []
    ranking_rows = []

    print("=" * 60)
    print("PREDICTGOAL - ENSEMBLE V2")
    print("=" * 60)

    print("Candidatos:", len(probabilities))
    print("Estrategias:", len(strategies))
    print("Temporadas avaliadas:", seasons[1:])

    for strategy in strategies:

        print(f"\nEstrategia: {strategy}")

        strategy_frames = []

        for season in seasons[1:]:

            train_mask = (
                metadata["season"] < season
            ).to_numpy()

            validation_mask = (
                metadata["season"] == season
            ).to_numpy()

            train_probabilities = {
                name: values[train_mask]
                for name, values in probabilities.items()
            }

            validation_probabilities = {
                name: values[validation_mask]
                for name, values in probabilities.items()
            }

            train_targets = metadata.loc[
                train_mask, "target"
            ]

            validation_targets = metadata.loc[
                validation_mask, "target"
            ]

            if strategy == "baseline_hybrid":

                weights = BASELINE_WEIGHTS.copy()

            elif strategy == "equal_weights":

                weights = create_equal_weights(
                    probabilities
                )

            else:

                weights = optimize_weights(
                    train_probabilities,
                    train_targets,
                    **WEIGHT_STRATEGIES[strategy],
                )

            combined = combine_probabilities(
                validation_probabilities,
                weights,
            )

            metrics = evaluate_predictions(
                validation_targets,
                combined,
            )

            metrics.pop("confusion_matrix")

            fold_rows.append({
                "strategy": strategy,
                "season": season,
                **metrics,
            })

            for candidate, weight in weights.items():

                weight_rows.append({
                    "strategy": strategy,
                    "season": season,
                    "candidate": candidate,
                    "weight": weight,
                })

            frame = metadata.loc[
                validation_mask
            ].copy()

            frame.insert(0, "strategy", strategy)

            frame[PROBABILITY_COLUMNS] = combined

            strategy_frames.append(frame)

            print(
                f"{season} | "
                f"ACC={metrics['accuracy']:.4f} | "
                f"LOSS={metrics['log_loss']:.6f} | "
                f"BRIER={metrics['brier_score']:.6f}",
                flush=True,
            )

        strategy_predictions = pd.concat(
            strategy_frames,
            ignore_index=True,
        )

        metrics = evaluate_predictions(
            strategy_predictions["target"],
            strategy_predictions[
                PROBABILITY_COLUMNS
            ].to_numpy(),
        )

        metrics.pop("confusion_matrix")

        ranking_rows.append({
            "strategy": strategy,
            "matches": len(strategy_predictions),
            **metrics,
        })

        prediction_frames.append(
            strategy_predictions
        )

    ranking = pd.DataFrame(ranking_rows)

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    folds = pd.DataFrame(fold_rows)

    weights = pd.DataFrame(weight_rows)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking.to_csv(
        REPORTS_DIR / "ensemble_v2_ranking.csv",
        index=False,
    )

    folds.to_csv(
        REPORTS_DIR / "ensemble_v2_folds.csv",
        index=False,
    )

    weights.to_csv(
        REPORTS_DIR / "ensemble_v2_weights.csv",
        index=False,
    )

    predictions.to_csv(
        REPORTS_DIR / "ensemble_v2_predictions.csv",
        index=False,
    )

    print("\nRANKING FINAL")

    columns = [
        "rank",
        "strategy",
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
        "predicted_draws",
    ]

    print(
        ranking[columns].to_string(index=False)
    )

    print("\nEstrategias:", len(strategies))
    print("Avaliacoes temporais:", len(folds))
    print("Previsoes:", len(predictions))
    print("Novos treinamentos de modelos: 0")

    print(
        "Tempo total:",
        round(time.perf_counter() - started, 2),
        "segundos",
    )


if __name__ == "__main__":

    run_benchmark()