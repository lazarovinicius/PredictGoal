import time
import numpy as np
import pandas as pd

from itertools import product

from backend.experiments.v2.config import (
    REPORTS_DIR,
    CV_VALIDATION_SEASONS,
)

from backend.experiments.v2.dixon_coles_training import (
    fit_dixon_coles,
    predict_dixon_coles,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


DECAYS = (0.0010, 0.0019, 0.0038)

UPDATE_INTERVALS = (14, 28)


def run_benchmark():

    start = time.perf_counter()

    matches = pd.read_csv(
        "data/processed/premier_league/"
        "historical_matches.csv"
    )

    matches["date"] = pd.to_datetime(
        matches["date"]
    ).dt.normalize()

    matches = matches[
        matches["date"] < "2023-07-01"
    ].copy()

    records = []
    predictions = []
    ranking_records = []

    total_fits = 0

    configurations = list(product(
        DECAYS,
        UPDATE_INTERVALS,
    ))

    print("=" * 60)
    print("PREDICTGOAL - DIXON COLES DINAMICO")
    print("=" * 60)

    for decay, interval in configurations:

        name = f"dc_dynamic_{decay:.4f}_{interval}d"

        all_targets = []
        all_probabilities = []

        configuration_fits = 0

        for season in CV_VALIDATION_SEASONS:

            validation = matches[
                matches["season"] == season
            ].sort_values(
                ["date", "match_id"]
            )

            if len(validation) != 380:
                raise ValueError(
                    f"Temporada incompleta: {season}"
                )

            model = None
            last_update = None

            fold_probabilities = []
            fold_targets = []

            fold_fits = 0

            for match in validation.itertuples():

                date = match.date

                needs_update = (
                    model is None
                    or (date - last_update).days >= interval
                )

                if needs_update:

                    model = fit_dixon_coles(
                        matches,
                        date,
                        decay=decay,
                    )

                    last_update = date

                    fold_fits += 1
                    total_fits += 1
                    configuration_fits += 1

                result = predict_dixon_coles(
                    model,
                    match.home_team,
                    match.away_team,
                )

                p = [
                    result["away_probability"],
                    result["draw_probability"],
                    result["home_probability"],
                ]

                fold_probabilities.append(p)
                fold_targets.append(int(match.target))

                predictions.append({
                    "configuration": name,
                    "season": season,
                    "match_id": match.match_id,
                    "target": int(match.target),
                    "away_probability": p[0],
                    "draw_probability": p[1],
                    "home_probability": p[2],
                    "model_cutoff": str(last_update.date()),
                })

            probabilities = np.asarray(
                fold_probabilities
            )

            targets = np.asarray(fold_targets)

            metrics = evaluate_predictions(
                targets,
                probabilities,
            )

            all_targets.append(targets)
            all_probabilities.append(probabilities)

            records.append({
                "configuration": name,
                "season": season,
                "decay": decay,
                "update_interval": interval,
                "fits": fold_fits,
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "draw_recall": metrics["draw_recall"],
            })

            print(
                f"{name} - {season} - "
                f"Fits: {fold_fits} - "
                f"Acc: {metrics['accuracy']:.4f} - "
                f"Loss: {metrics['log_loss']:.6f}",
                flush=True,
            )

        final = evaluate_predictions(
            np.concatenate(all_targets),
            np.vstack(all_probabilities),
        )

        ranking_records.append({
            "configuration": name,
            "decay": decay,
            "update_interval": interval,
            "fits": configuration_fits,
            "accuracy": final["accuracy"],
            "f1_macro": final["f1_macro"],
            "log_loss": final["log_loss"],
            "brier_score": final["brier_score"],
            "draw_recall": final["draw_recall"],
            "predicted_draws": final["predicted_draws"],
            "correct_predictions": final[
                "correct_predictions"
            ],
        })

    ranking = pd.DataFrame(
        ranking_records
    ).sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0, "rank", range(1, len(ranking) + 1)
    )

    pd.DataFrame(records).to_csv(
        REPORTS_DIR / "dynamic_dc_folds.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        REPORTS_DIR / "dynamic_dc_predictions.csv",
        index=False,
    )

    ranking.to_csv(
        REPORTS_DIR / "dynamic_dc_ranking.csv",
        index=False,
    )

    print("\nRANKING DIXON COLES DINAMICO")
    print(ranking.to_string(index=False))

    print("\nTreinamentos:", total_fits)
    print("Previsoes:", len(predictions))
    print(f"Tempo total: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    run_benchmark()