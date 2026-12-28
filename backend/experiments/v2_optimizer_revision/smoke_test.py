import numpy as np
import pandas as pd

from backend.experiments.v2_optimizer_revision.config import (
    SELECTED_CANDIDATE,
    BASELINE_CANDIDATE,
)

from backend.experiments.v2_optimizer_revision.run_test import (
    validate_test_predictions,
    evaluate_by_season,
)

from backend.experiments.v2_optimizer_revision.finalist_evaluation import (
    evaluate_candidates,
    build_prediction_report,
)


def create_simulated_data():

    size = 760

    dates = pd.date_range(
        "2024-08-16",
        periods=size,
        freq="D",
    )

    targets = np.resize(
        [0, 1, 2],
        size,
    )

    evaluation = pd.DataFrame({
        "match_id": [
            f"simulated_{i}" for i in range(size)
        ],
        "season": (
            ["2024-25"] * 380
            + ["2025-26"] * 380
        ),
        "date": dates,
        "home_team": ["Home"] * size,
        "away_team": ["Away"] * size,
        "target": targets,
    })

    data = {
        "evaluation": evaluation,
        "y_evaluation": evaluation["target"],
    }

    results = {
        "predictions": {
            SELECTED_CANDIDATE: np.tile(
                [0.30, 0.25, 0.45],
                (size, 1),
            ),
            BASELINE_CANDIDATE: np.tile(
                [0.33, 0.24, 0.43],
                (size, 1),
            ),
        },
        "execution_times": {
            SELECTED_CANDIDATE: 0.0,
            BASELINE_CANDIDATE: 0.0,
        },
        "dc_cutoffs": [
            date.strftime("%Y-%m-%d")
            for date in dates
        ],
        "dc_refits": size,
    }

    return data, results

def main():

    data, results = create_simulated_data()

    metrics = evaluate_candidates(
        data,
        results,
    )

    predictions = build_prediction_report(
        data,
        results,
    )

    season_metrics = evaluate_by_season(
        data,
        results,
    )

    validate_test_predictions(
        data,
        predictions,
    )

    assert len(metrics) == 2
    assert len(predictions) == 1520
    assert len(season_metrics) == 4

    print("[OK] Metricas gerais")
    print("[OK] Metricas por temporada")
    print("[OK] Integracao dos servicos")

    invalid = predictions.copy()

    index = invalid.loc[
        invalid["candidate"] == SELECTED_CANDIDATE
    ].index[0]

    invalid.loc[index, "dc_model_cutoff"] = (
        pd.Timestamp(invalid.loc[index, "date"])
        + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    try:

        validate_test_predictions(
            data,
            invalid,
        )

    except ValueError as error:

        if str(error) != "Vazamento temporal.":
            raise

        print("[OK] Data de corte futura rejeitada")

    else:

        raise AssertionError(
            "Vazamento temporal nao detectado."
        )

    print("[OK] Teste de integracao concluido")


if __name__ == "__main__":
    main()