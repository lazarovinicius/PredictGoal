import pandas as pd

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.ensemble_v2_data import (
    load_predictions,
)

from backend.experiments.v2.ensemble_service import (
    combine_probabilities,
)

from backend.experiments.v2.ensemble_v2_candidates import (
    BASELINE_WEIGHTS,
)

from backend.experiments.v2.draw_diagnostics import (
    diagnose_draws,
)


def main():

    metadata, probabilities = load_predictions()

    candidates = probabilities.copy()

    candidates["baseline_hybrid"] = combine_probabilities(
        probabilities,
        BASELINE_WEIGHTS,
    )

    rows = []

    for name, predictions in candidates.items():

        metrics = diagnose_draws(
            metadata["target"],
            predictions,
        )

        rows.append({
            "candidate": name,
            **metrics,
        })

    ranking = pd.DataFrame(rows)

    ranking = ranking.sort_values(
        ["draw_auc", "draw_brier_score"],
        ascending=[False, True],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking.to_csv(
        REPORTS_DIR / "draw_diagnostics_ranking.csv",
        index=False,
    )

    columns = [
        "rank",
        "candidate",
        "draw_auc",
        "draw_brier_score",
        "mean_draw_probability",
        "draw_calibration_bias",
        "predicted_draws",
        "correct_draws",
    ]

    print("=" * 60)
    print("PREDICTGOAL - DIAGNOSTICO DE EMPATES")
    print("=" * 60)

    print(
        ranking[columns].to_string(index=False)
    )

    print("\nCandidatos:", len(ranking))
    print("Partidas por candidato:", len(metadata))
    print("Novos treinamentos: 0")


if __name__ == "__main__":
    main()