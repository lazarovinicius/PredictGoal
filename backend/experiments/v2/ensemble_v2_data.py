import numpy as np
import pandas as pd

from backend.experiments.v2.config import (
    REPORTS_DIR,
    CV_VALIDATION_SEASONS,
)

from backend.experiments.v2.ensemble_service import (
    PROBABILITY_COLUMNS,
)

from backend.experiments.v2.ensemble_v2_candidates import (
    CANDIDATE_GROUPS,
)


METADATA_COLUMNS = [
    "season",
    "match_id",
    "target",
]


def load_predictions():

    reference = None
    probabilities = {}

    for filename, candidates in CANDIDATE_GROUPS.items():

        dataset = pd.read_csv(
            REPORTS_DIR / filename
        )

        for candidate in candidates:

            rows = dataset[
                dataset["configuration"] == candidate
            ].sort_values(
                ["season", "match_id"]
            ).reset_index(drop=True)

            if len(rows) != 1520:
                raise ValueError(
                    f"Previsoes incompletas: {candidate}"
                )

            if rows.duplicated(
                ["season", "match_id"]
            ).any():
                raise ValueError(
                    f"Partidas duplicadas: {candidate}"
                )

            if set(rows["season"]) != set(
                CV_VALIDATION_SEASONS
            ):
                raise ValueError(
                    f"Temporadas invalidas: {candidate}"
                )

            if not rows.groupby("season").size().eq(380).all():
                raise ValueError(
                    f"Quantidade incorreta por temporada: {candidate}"
                )

            metadata = rows[
                METADATA_COLUMNS
            ].copy()

            if metadata.isna().any().any():
                raise ValueError(
                    f"Metadados ausentes: {candidate}"
                )

            if not metadata["target"].isin(
                [0, 1, 2]
            ).all():
                raise ValueError(
                    f"Targets invalidos: {candidate}"
                )

            if reference is None:

                reference = metadata

            elif not reference.equals(metadata):

                raise ValueError(
                    f"Partidas desalinhadas: {candidate}"
                )

            values = rows[
                PROBABILITY_COLUMNS
            ].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Probabilidades invalidas: {candidate}"
                )

            if ((values < 0) | (values > 1)).any():
                raise ValueError(
                    f"Probabilidades fora do limite: {candidate}"
                )

            if not np.allclose(
                values.sum(axis=1),
                1.0,
                atol=1e-6,
                rtol=0,
            ):
                raise ValueError(
                    f"Somas invalidas: {candidate}"
                )

            probabilities[candidate] = values

    return reference, probabilities