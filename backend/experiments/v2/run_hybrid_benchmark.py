import time
import numpy as np
import pandas as pd

from backend.experiments.v2.config import (
    REPORTS_DIR,
)

from backend.experiments.v2.hybrid_service import (
    load_hybrid_predictions,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


def run_benchmark():

    start = time.perf_counter()

    reference, candidates = (
        load_hybrid_predictions()
    )

    targets = reference["target"].to_numpy()

    rf_models = [
        name for name in candidates
        if name.startswith("rf_")
    ]

    dc_models = [
        name for name in candidates
        if name.startswith("dc_")
    ]

    records = []

    total = (
        len(rf_models)
        * len(dc_models)
        * 21
    )

    completed = 0

    print("=" * 60)
    print("PREDICTGOAL - ENSEMBLE HIBRIDO")
    print("=" * 60)

    print("Modelos RF:", len(rf_models))
    print("Modelos DC:", len(dc_models))
    print("Combinacoes:", total)

    for rf_name in rf_models:

        for dc_name in dc_models:

            for percentage in range(0, 101, 5):

                rf_weight = percentage / 100
                dc_weight = 1 - rf_weight

                probabilities = (
                    rf_weight * candidates[rf_name]
                    + dc_weight * candidates[dc_name]
                )

                metrics = evaluate_predictions(
                    targets,
                    probabilities,
                )

                records.append({
                    "rf_model": rf_name,
                    "dc_model": dc_name,
                    "rf_weight": rf_weight,
                    "dc_weight": dc_weight,
                    "accuracy": metrics["accuracy"],
                    "f1_macro": metrics["f1_macro"],
                    "log_loss": metrics["log_loss"],
                    "brier_score": metrics["brier_score"],
                    "draw_recall": metrics["draw_recall"],
                    "predicted_draws": metrics[
                        "predicted_draws"
                    ],
                    "correct_predictions": metrics[
                        "correct_predictions"
                    ],
                })

                completed += 1

                if completed % 50 == 0 or completed == total:

                    print(
                        f"[{completed}/{total}] "
                        "Combinacoes avaliadas",
                        flush=True,
                    )

    ranking = pd.DataFrame(records)

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    ranking.to_csv(
        REPORTS_DIR / "hybrid_benchmark_ranking.csv",
        index=False,
    )

    columns = [
        "rf_model",
        "dc_model",
        "rf_weight",
        "dc_weight",
        "accuracy",
        "log_loss",
        "brier_score",
        "draw_recall",
    ]

    print("\nTOP 10 - LOG LOSS")

    print(
        ranking[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nTOP 10 - ACURACIA")

    print(
        ranking.sort_values(
            ["accuracy", "log_loss"],
            ascending=[False, True],
        )[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nTOP 5 - EMPATES")

    print(
        ranking.sort_values(
            ["draw_recall", "log_loss"],
            ascending=[False, True],
        )[columns]
        .head(5)
        .to_string(index=False)
    )

    print("\nCombinacoes concluidas:", completed)
    print("Novos treinamentos: 0")

    print(
        f"Tempo total: "
        f"{time.perf_counter() - start:.2f}s"
    )


if __name__ == "__main__":
    run_benchmark()