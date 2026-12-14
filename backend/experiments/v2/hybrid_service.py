import numpy as np
import pandas as pd

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.ensemble_service import (
    load_ensemble_predictions,
    combine_probabilities,
)


DC_CONFIGURATIONS = (
    "dc_dynamic_0.0019_14d",
    "dc_dynamic_0.0019_28d",
    "dc_dynamic_0.0038_14d",
    "dc_dynamic_0.0038_28d",
)

KEYS = ["season", "match_id", "target"]

PROBABILITY_COLUMNS = [
    "away_probability",
    "draw_probability",
    "home_probability",
]


def load_hybrid_predictions():

    reference, rf = load_ensemble_predictions()

    candidates = dict(rf)

    candidates["rf_ensemble_loss"] = (
        combine_probabilities(
            rf,
            {
                "rf_v2_013": 0.90,
                "rf_v2_016": 0.10,
            },
        )
    )

    candidates["rf_ensemble_accuracy"] = (
        combine_probabilities(
            rf,
            {
                "rf_v2_007": 0.75,
                "rf_v2_016": 0.25,
            },
        )
    )

    candidates["rf_ensemble_intermediate"] = (
        combine_probabilities(
            rf,
            {
                "rf_v2_013": 0.85,
                "rf_v2_016": 0.15,
            },
        )
    )

    dc = pd.read_csv(
        REPORTS_DIR / "dynamic_dc_predictions.csv"
    )

    for configuration in DC_CONFIGURATIONS:

        selected = dc[
            dc["configuration"] == configuration
        ].copy()

        if len(selected) != len(reference):
            raise ValueError(
                f"Quantidade invalida: {configuration}"
            )

        if selected.duplicated(
            ["season", "match_id"]
        ).any():
            raise ValueError("Partidas duplicadas.")

        aligned = reference[KEYS].merge(
            selected[KEYS + PROBABILITY_COLUMNS],
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False,
        )

        p = aligned[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)

        if not np.isfinite(p).all():
            raise ValueError(
                f"Probabilidades ausentes: {configuration}"
            )

        if np.any(p < 0) or np.any(p > 1):
            raise ValueError("Probabilidades invalidas.")

        if not np.allclose(
            p.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("Soma invalida.")

        candidates[configuration] = p

    return reference, candidates