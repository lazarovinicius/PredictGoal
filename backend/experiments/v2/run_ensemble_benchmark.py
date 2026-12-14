import time
import numpy as np
import pandas as pd

from itertools import product

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.ensemble_service import (
    NORMAL_MODELS,
    BALANCED_MODELS,
    SELECTED_MODELS,
    load_ensemble_predictions,
    combine_probabilities,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


def create_configurations():

    configurations = {}

    for model in SELECTED_MODELS:
        configurations[model] = {model: 1.0}

    for normal, balanced in product(
        NORMAL_MODELS,
        BALANCED_MODELS,
    ):

        for percentage in range(0, 101, 5):

            weight = percentage / 100

            name = (
                f"{normal}_{balanced}"
                f"_normal_{percentage:03d}"
            )

            configurations[name] = {
                normal: weight,
                balanced: 1 - weight,
            }

    for percentage in range(0, 101, 5):

        weight = percentage / 100

        weights = {
            model: weight / len(NORMAL_MODELS)
            for model in NORMAL_MODELS
        }

        weights.update({
            model: (1 - weight) / len(BALANCED_MODELS)
            for model in BALANCED_MODELS
        })

        configurations[
            f"group_ensemble_normal_{percentage:03d}"
        ] = weights

    return configurations


def run_benchmark():

    start = time.perf_counter()

    metadata, probabilities = load_ensemble_predictions()

    configurations = create_configurations()

    seasons = sorted(metadata["season"].unique())

    records = []
    temporal_records = []

    print("=" * 60)
    print("PREDICTGOAL - ENSEMBLE V2")
    print("=" * 60)

    print("Configuracoes:", len(configurations))
    print("Partidas:", len(metadata))

    combined_predictions = {}

    for name, weights in configurations.items():

        combined = combine_probabilities(
            probabilities,
            weights,
        )

        combined_predictions[name] = combined

        metrics = evaluate_predictions(
            metadata["target"],
            combined,
        )

        records.append({
            "configuration": name,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "draw_recall": metrics["draw_recall"],
            "predicted_draws": metrics["predicted_draws"],
            "correct_predictions": metrics["correct_predictions"],
        })

    ranking = pd.DataFrame(records).sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(0, "rank", range(1, len(ranking) + 1))

    ranking.to_csv(
        REPORTS_DIR / "ensemble_benchmark_ranking.csv",
        index=False,
    )

    # Selecao temporal dos pesos

    temporal_predictions = []
    temporal_targets = []

    for index in range(1, len(seasons)):

        previous_seasons = seasons[:index]
        validation_season = seasons[index]

        train_mask = metadata["season"].isin(
            previous_seasons
        ).to_numpy()

        validation_mask = (
            metadata["season"] == validation_season
        ).to_numpy()

        candidates = []

        for name, combined in combined_predictions.items():

            metrics = evaluate_predictions(
                metadata.loc[train_mask, "target"],
                combined[train_mask],
            )

            candidates.append((
                metrics["log_loss"],
                metrics["brier_score"],
                -metrics["accuracy"],
                name,
            ))

        best_name = min(candidates)[3]

        validation_probs = combined_predictions[
            best_name
        ][validation_mask]

        targets = metadata.loc[
            validation_mask, "target"
        ].to_numpy()

        metrics = evaluate_predictions(
            targets,
            validation_probs,
        )

        temporal_predictions.append(validation_probs)
        temporal_targets.append(targets)

        temporal_records.append({
            "season": validation_season,
            "selected_configuration": best_name,
            "selection_matches": int(train_mask.sum()),
            "validation_matches": len(targets),
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "draw_recall": metrics["draw_recall"],
        })

    temporal_results = pd.DataFrame(temporal_records)

    temporal_results.to_csv(
        REPORTS_DIR / "ensemble_temporal_results.csv",
        index=False,
    )

    final_metrics = evaluate_predictions(
        np.concatenate(temporal_targets),
        np.vstack(temporal_predictions),
    )

    columns = [
        "configuration",
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
    ]

    print("\nTOP 10 - LOG LOSS")
    print(ranking[columns].head(10).to_string(index=False))

    print("\nTOP 10 - ACURACIA")
    print(
        ranking.sort_values(
            "accuracy", ascending=False
        )[columns].head(10).to_string(index=False)
    )

    print("\nTOP 5 - EMPATES")
    print(
        ranking.sort_values(
            "draw_recall", ascending=False
        )[columns].head(5).to_string(index=False)
    )

    print("\nVALIDACAO TEMPORAL DOS PESOS")
    print(temporal_results.to_string(index=False))

    print("\nRESULTADO TEMPORAL CONSOLIDADO")

    for metric in [
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
    ]:
        print(f"{metric}: {final_metrics[metric]:.6f}")

    print("\nConfiguracoes avaliadas:", len(configurations))
    print("Novos treinamentos: 0")
    print(f"Tempo total: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    run_benchmark()