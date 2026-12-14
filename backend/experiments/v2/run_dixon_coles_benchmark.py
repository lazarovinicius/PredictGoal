import time
import numpy as np
import pandas as pd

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


DECAYS = (
    0.0,
    0.0005,
    0.0010,
    0.0019,
    0.0038,
)


def run_benchmark():

    start = time.perf_counter()

    matches = pd.read_csv(
        "data/processed/premier_league/"
        "historical_matches.csv"
    )

    matches["date"] = pd.to_datetime(
        matches["date"]
    )

    matches = matches[
        matches["date"] < "2023-07-01"
    ].copy()

    records = []
    predictions = []
    ranking_records = []

    completed = 0
    total = len(DECAYS) * len(CV_VALIDATION_SEASONS)

    print("=" * 60)
    print("PREDICTGOAL - DIXON COLES V2")
    print("=" * 60)

    for decay in DECAYS:

        all_targets = []
        all_probabilities = []

        configuration = f"dc_{decay:.4f}"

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

            cutoff = validation["date"].min()

            model = fit_dixon_coles(
                matches,
                cutoff,
                decay=decay,
            )

            fold_probabilities = []

            for match in validation.itertuples():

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

                predictions.append({
                    "configuration": configuration,
                    "season": season,
                    "match_id": match.match_id,
                    "target": int(match.target),
                    "away_probability": p[0],
                    "draw_probability": p[1],
                    "home_probability": p[2],
                    "home_expected_goals": result[
                        "home_expected_goals"
                    ],
                    "away_expected_goals": result[
                        "away_expected_goals"
                    ],
                })

            probabilities = np.asarray(
                fold_probabilities
            )

            targets = validation[
                "target"
            ].to_numpy()

            metrics = evaluate_predictions(
                targets,
                probabilities,
            )

            all_targets.append(targets)
            all_probabilities.append(probabilities)

            records.append({
                "configuration": configuration,
                "season": season,
                "decay": decay,
                "train_matches": model["matches"],
                "validation_matches": len(validation),
                "rho": model["rho"],
                "home_advantage": model[
                    "home_advantage"
                ],
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "draw_recall": metrics["draw_recall"],
                "predicted_draws": metrics[
                    "predicted_draws"
                ],
            })

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{configuration} - {season} - "
                f"Acc: {metrics['accuracy']:.4f} - "
                f"Loss: {metrics['log_loss']:.6f} - "
                f"Rho: {model['rho']:.4f}",
                flush=True,
            )

        final = evaluate_predictions(
            np.concatenate(all_targets),
            np.vstack(all_probabilities),
        )

        ranking_records.append({
            "configuration": configuration,
            "decay": decay,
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
        REPORTS_DIR / "dixon_coles_benchmark_folds.csv",
        index=False,
    )

    pd.DataFrame(predictions).to_csv(
        REPORTS_DIR / "dixon_coles_benchmark_predictions.csv",
        index=False,
    )

    ranking.to_csv(
        REPORTS_DIR / "dixon_coles_benchmark_ranking.csv",
        index=False,
    )

    print("\nRANKING DIXON COLES")
    print(ranking.to_string(index=False))

    print("\nTreinamentos concluidos:", completed)
    print("Previsoes registradas:", len(predictions))
    print(f"Tempo total: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    run_benchmark()