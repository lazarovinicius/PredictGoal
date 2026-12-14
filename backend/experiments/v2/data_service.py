import numpy as np
import pandas as pd

from backend.experiments.v2.config import (
    DATASET_PATH,
    EXPECTED_FEATURES,
    EXPECTED_MATCHES,
    METADATA_COLUMNS,
    DEVELOPMENT_SEASONS,
    CV_VALIDATION_SEASONS,
    RESERVED_SEASONS,
    TARGET_COLUMN,
)


def load_experiment_data():
    dataset = pd.read_csv(DATASET_PATH)

    if len(dataset) != EXPECTED_MATCHES:
        raise ValueError("Quantidade incorreta de partidas.")

    dataset["date"] = pd.to_datetime(
        dataset["date"], errors="raise"
    )

    if dataset["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    development = dataset[
        dataset["season"].isin(DEVELOPMENT_SEASONS)
    ].copy()

    if len(development) != 2660:
        raise ValueError(
            "Quantidade incorreta de partidas de desenvolvimento."
        )

    if development["season"].isin(RESERVED_SEASONS).any():
        raise ValueError("Temporadas reservadas encontradas.")

    if set(development[TARGET_COLUMN].unique()) != {0, 1, 2}:
        raise ValueError("Classes invalidas.")

    feature_columns = [
        column
        for column in development.columns
        if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError("Quantidade incorreta de features.")

    forbidden = {
        "home_goals",
        "away_goals",
        "total_goals",
        "result",
        "target",
        "status",
        "source",
        "original_date",
        "date_corrected",
    }

    if forbidden.intersection(feature_columns):
        raise ValueError("Features proibidas encontradas.")

    X = development[feature_columns]

    if not all(
        pd.api.types.is_numeric_dtype(X[column])
        for column in feature_columns
    ):
        raise ValueError("Features nao numericas.")

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Valores infinitos encontrados.")

    return development, feature_columns


def create_temporal_folds(dataset, feature_columns):
    folds = []

    for season in CV_VALIDATION_SEASONS:
        validation = dataset[
            dataset["season"] == season
        ].copy()

        cutoff = validation["date"].min()

        train = dataset[
            dataset["date"] < cutoff
        ].copy()

        if len(validation) != 380:
            raise ValueError("Validacao incompleta.")

        if train.empty:
            raise ValueError("Treinamento vazio.")

        if train["date"].max() >= cutoff:
            raise ValueError("Vazamento temporal.")

        if set(train[TARGET_COLUMN].unique()) != {0, 1, 2}:
            raise ValueError("Classes de treino invalidas.")

        folds.append({
            "season": season,
            "X_train": train[feature_columns],
            "y_train": train[TARGET_COLUMN].astype(int),
            "X_validation": validation[feature_columns],
            "y_validation": validation[TARGET_COLUMN].astype(int),
            "train_matches": len(train),
            "validation_matches": len(validation),
        })

    return folds