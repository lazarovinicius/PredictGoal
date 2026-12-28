import pandas as pd

from backend.experiments.v2.config import (
    DATASET_PATH,
    DEVELOPMENT_SEASONS,
    VALIDATION_SEASON,
    RESERVED_SEASONS,
)

from backend.experiments.v2.finalist_config import (
    FEATURE_CONFIGURATION,
)

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)


DATA_DIR = DATASET_PATH.parent


def read_dataset(filename, expected_matches, seasons):

    dataset = pd.read_csv(
        DATA_DIR / filename
    )

    dataset["date"] = pd.to_datetime(
        dataset["date"],
        errors="raise",
    ).dt.normalize()

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if dataset.shape != (expected_matches, 495):
        raise ValueError(
            f"Dimensoes invalidas: {filename}"
        )

    if dataset["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    if set(dataset["season"]) != set(seasons):
        raise ValueError("Temporadas invalidas.")

    if not dataset.groupby("season").size().eq(380).all():
        raise ValueError("Temporada incompleta.")

    if not dataset["target"].isin([0, 1, 2]).all():
        raise ValueError("Classes invalidas.")

    return dataset

def load_finalist_data(stage="validation"):

    if stage not in ("validation", "test"):
        raise ValueError("Etapa invalida.")

    development = read_dataset(
        "ml_dataset_v2.csv",
        2660,
        DEVELOPMENT_SEASONS,
    )

    validation = read_dataset(
        "ml_dataset_v2_validation.csv",
        380,
        [VALIDATION_SEASON],
    )

    if stage == "validation":

        training = development
        evaluation = validation

    else:

        training = pd.concat(
            [development, validation],
            ignore_index=True,
        )

        evaluation = read_dataset(
            "ml_dataset_v2_test.csv",
            760,
            RESERVED_SEASONS,
        )

    if training["date"].max() >= evaluation["date"].min():
        raise ValueError("Vazamento temporal.")

    if set(training["match_id"]) & set(evaluation["match_id"]):
        raise ValueError("Partidas compartilhadas.")

    features = list(
        create_combined_configurations()[
            FEATURE_CONFIGURATION
        ]
    )

    if len(features) != 356 or len(set(features)) != 356:
        raise ValueError("Features invalidas.")

    return {
        "stage": stage,
        "training": training,
        "evaluation": evaluation,
        "feature_columns": features,
        "X_train": training[features],
        "y_train": training["target"],
        "X_evaluation": evaluation[features],
        "y_evaluation": evaluation["target"],
    }