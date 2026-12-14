import time
import numpy as np
import pandas as pd

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.ensemble_service import (
    load_ensemble_predictions,
    combine_probabilities,
)

from backend.experiments.v2.calibration_service import (
    CALIBRATION_METHODS,
    fit_calibrator,
    apply_calibrator,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


CANDIDATES = {
    "rf_v2_013": {
        "rf_v2_013": 1.0,
    },
    "rf_v2_027": {
        "rf_v2_027": 1.0,
    },
    "rf_v2_016": {
        "rf_v2_016": 1.0,
    },
    "ensemble_best_loss": {
        "rf_v2_013": 0.90,
        "rf_v2_016": 0.10,
    },
    "ensemble_best_accuracy": {
        "rf_v2_007": 0.75,
        "rf_v2_016": 0.25,
    },
    "ensemble_intermediate": {
        "rf_v2_013": 0.85,
        "rf_v2_016": 0.15,
    },
}


def run_benchmark():

    start = time.perf_counter()

    metadata, probabilities = load_ensemble_predictions()

    seasons = sorted(metadata["season"].unique())

    records = []
    consolidated = []
    prediction_records = []

    print("=" * 60)
    print("PREDICTGOAL - CALIBRACAO V2")
    print("=" * 60)

    total = (
        len(CANDIDATES)
        * len(CALIBRATION_METHODS)
        * (len(seasons) - 1)
    )

    completed = 0

    print("Candidatos:", len(CANDIDATES))
    print("Metodos:", len(CALIBRATION_METHODS))
    print("Avaliacoes:", total)

    for name, weights in CANDIDATES.items():

        combined = combine_probabilities(
            probabilities,
            weights,
        )

        for method in CALIBRATION_METHODS:

            all_targets = []
            all_probabilities = []

            for index in range(1, len(seasons)):

                season = seasons[index]

                train_mask = metadata["season"].isin(
                    seasons[:index]
                ).to_numpy()

                validation_mask = metadata["season"].eq(
                    season
                ).to_numpy()

                train_targets = metadata.loc[
                    train_mask, "target"
                ].to_numpy()

                targets = metadata.loc[
                    validation_mask, "target"
                ].to_numpy()

                calibrator = fit_calibrator(
                    combined[train_mask],
                    train_targets,
                    method,
                )

                calibrated = apply_calibrator(
                    combined[validation_mask],
                    calibrator,
                )

                metrics = evaluate_predictions(
                    targets,
                    calibrated,
                )

                all_targets.append(targets)
                all_probabilities.append(calibrated)

                records.append({
                    "candidate": name,
                    "method": method,
                    "season": season,
                    "calibration_matches": len(train_targets),
                    "validation_matches": len(targets),
                    "accuracy": metrics["accuracy"],
                    "f1_macro": metrics["f1_macro"],
                    "log_loss": metrics["log_loss"],
                    "brier_score": metrics["brier_score"],
                    "draw_recall": metrics["draw_recall"],
                    "temperature": calibrator.get(
                        "temperature"
                    ),
                })

                match_ids = metadata.loc[
                    validation_mask, "match_id"
                ]

                for match_id, target, p in zip(
                    match_ids,
                    targets,
                    calibrated,
                    strict=True,
                ):

                    prediction_records.append({
                        "candidate": name,
                        "method": method,
                        "season": season,
                        "match_id": match_id,
                        "target": int(target),
                        "away_probability": float(p[0]),
                        "draw_probability": float(p[1]),
                        "home_probability": float(p[2]),
                    })

                completed += 1

                print(
                    f"[{completed}/{total}] "
                    f"{name} | {method} | {season} | "
                    f"Acc: {metrics['accuracy']:.4f} | "
                    f"Loss: {metrics['log_loss']:.6f}"
                )

            final_metrics = evaluate_predictions(
                np.concatenate(all_targets),
                np.vstack(all_probabilities),
            )

            consolidated.append({
                "candidate": name,
                "method": method,
                "matches": sum(map(len, all_targets)),
                "accuracy": final_metrics["accuracy"],
                "f1_macro": final_metrics["f1_macro"],
                "log_loss": final_metrics["log_loss"],
                "brier_score": final_metrics["brier_score"],
                "draw_recall": final_metrics["draw_recall"],
                "predicted_draws": final_metrics[
                    "predicted_draws"
                ],
                "correct_predictions": final_metrics[
                    "correct_predictions"
                ],
            })

    ranking = pd.DataFrame(consolidated)

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0, "rank", range(1, len(ranking) + 1)
    )

    pd.DataFrame(records).to_csv(
        REPORTS_DIR / "calibration_benchmark_folds.csv",
        index=False,
    )

    pd.DataFrame(prediction_records).to_csv(
        REPORTS_DIR / "calibration_benchmark_predictions.csv",
        index=False,
    )

    ranking.to_csv(
        REPORTS_DIR / "calibration_benchmark_ranking.csv",
        index=False,
    )

    columns = [
        "candidate",
        "method",
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
    ]

    print("\nTOP 10 - LOG LOSS")

    print(
        ranking[columns].head(10).to_string(
            index=False
        )
    )

    print("\nTOP 5 - ACURACIA")

    print(
        ranking.sort_values(
            "accuracy", ascending=False
        )[columns].head(5).to_string(index=False)
    )

    print("\nTOP 5 - EMPATES")

    print(
        ranking.sort_values(
            "draw_recall", ascending=False
        )[columns].head(5).to_string(index=False)
    )

    print("\nAvaliacoes concluidas:", completed)
    print("Configuracoes finais:", len(ranking))
    print("Previsoes registradas:", len(prediction_records))
    print("Novos treinamentos Random Forest: 0")

    print(
        f"Tempo total: "
        f"{time.perf_counter() - start:.2f}s"
    )


if __name__ == "__main__":
    run_benchmark()