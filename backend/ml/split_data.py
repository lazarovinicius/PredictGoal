import argparse

import numpy as np
import pandas as pd

from backend.ml.config import (
    DATASET_PATH,
    EXPECTED_FEATURES,
    EXPECTED_MATCHES,
    METADATA_COLUMNS,
    TARGET_COLUMN,
    TRAIN_SEASONS,
    VALIDATION_SEASONS,
    TEST_SEASONS,
    WARMUP_SEASON,
    CLASS_ORDER,
)


def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset nao encontrado: {DATASET_PATH}"
        )

    dataset = pd.read_csv(DATASET_PATH)

    dataset["date"] = pd.to_datetime(
        dataset["date"],
        errors="raise",
    )

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if len(dataset) != EXPECTED_MATCHES:
        raise ValueError(
            "Quantidade incorreta de partidas."
        )

    if dataset["match_id"].duplicated().any():
        raise ValueError(
            "Existem partidas duplicadas."
        )

    if dataset[METADATA_COLUMNS].isna().any().any():
        raise ValueError(
            "Existem metadados ausentes."
        )

    if set(dataset[TARGET_COLUMN].unique()) != set(CLASS_ORDER):
        raise ValueError(
            "Classes da variavel alvo invalidas."
        )

    expected_seasons = set(
        TRAIN_SEASONS
        + VALIDATION_SEASONS
        + TEST_SEASONS
    )

    if set(dataset["season"].unique()) != expected_seasons:
        raise ValueError(
            "Temporadas diferentes das configuradas."
        )

    if not dataset["season"].value_counts().eq(380).all():
        raise ValueError(
            "Quantidade incorreta de partidas por temporada."
        )

    return dataset


def get_feature_columns(dataset):

    features = [
        column
        for column in dataset.columns
        if column not in METADATA_COLUMNS
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            "Quantidade incorreta de caracteristicas."
        )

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

    if forbidden.intersection(features):
        raise ValueError(
            "Caracteristicas proibidas encontradas."
        )

    numeric_columns = dataset[
        features
    ].select_dtypes(include="number").columns

    if len(numeric_columns) != EXPECTED_FEATURES:
        raise ValueError(
            "Existem caracteristicas nao numericas."
        )

    if np.isinf(
        dataset[features].to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "Existem valores infinitos."
        )

    return features


def validate_splits(train, validation, test):

    splits = {
        "Treinamento": train,
        "Validacao": validation,
        "Teste": test,
    }

    for name, split in splits.items():

        if split.empty:
            raise ValueError(
                f"Conjunto vazio: {name}"
            )

        if set(split[TARGET_COLUMN].unique()) != set(CLASS_ORDER):
            raise ValueError(
                f"Classes ausentes em {name}"
            )

    train_ids = set(train["match_id"])
    validation_ids = set(validation["match_id"])
    test_ids = set(test["match_id"])

    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):
        raise ValueError(
            "Sobreposicao entre os conjuntos."
        )

    if train["date"].max() >= validation["date"].min():
        raise ValueError(
            "Vazamento temporal entre treino e validacao."
        )

    if validation["date"].max() >= test["date"].min():
        raise ValueError(
            "Vazamento temporal entre validacao e teste."
        )


def split_dataset(dataset, use_warmup=False):

    train_seasons = list(TRAIN_SEASONS)

    if use_warmup:
        train_seasons.remove(WARMUP_SEASON)

    train = dataset.loc[
        dataset["season"].isin(train_seasons)
    ].copy()

    validation = dataset.loc[
        dataset["season"].isin(VALIDATION_SEASONS)
    ].copy()

    test = dataset.loc[
        dataset["season"].isin(TEST_SEASONS)
    ].copy()

    validate_splits(
        train,
        validation,
        test,
    )

    expected_train = 2280 if use_warmup else 2660

    if len(train) != expected_train:
        raise ValueError(
            "Quantidade incorreta de partidas de treino."
        )

    if len(validation) != 380 or len(test) != 760:
        raise ValueError(
            "Quantidade incorreta de partidas de avaliacao."
        )

    return train, validation, test


def prepare_ml_data(use_warmup=False):

    dataset = load_dataset()

    features = get_feature_columns(dataset)

    train, validation, test = split_dataset(
        dataset,
        use_warmup=use_warmup,
    )

    return {
        "X_train": train[features].copy(),
        "y_train": train[TARGET_COLUMN].copy(),

        "X_validation": validation[features].copy(),
        "y_validation": validation[TARGET_COLUMN].copy(),

        "X_test": test[features].copy(),
        "y_test": test[TARGET_COLUMN].copy(),

        "train_metadata": train[METADATA_COLUMNS].copy(),
        "validation_metadata": validation[METADATA_COLUMNS].copy(),
        "test_metadata": test[METADATA_COLUMNS].copy(),

        "feature_columns": features,
        "use_warmup": use_warmup,
    }


def print_split_summary(name, metadata):

    print(f"\n{name}")
    print("-" * 55)

    print(f"Partidas: {len(metadata)}")

    print(
        "Periodo:",
        metadata["date"].min().date(),
        "ate",
        metadata["date"].max().date(),
    )

    print(
        "Temporadas:",
        ", ".join(
            sorted(metadata["season"].unique())
        ),
    )


def main():

    parser = argparse.ArgumentParser(
        description="Divisao cronologica do PredictGoal"
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Utiliza 2016-17 apenas como aquecimento.",
    )

    args = parser.parse_args()

    data = prepare_ml_data(
        use_warmup=args.warmup
    )

    print("=" * 60)
    print("PREDICTGOAL - DIVISAO DOS DADOS")
    print("=" * 60)

    print(
        "\nAquecimento:",
        "ATIVADO" if args.warmup else "DESATIVADO",
    )

    print(
        "Caracteristicas:",
        len(data["feature_columns"]),
    )

    print_split_summary(
        "TREINAMENTO",
        data["train_metadata"],
    )

    print("\nDistribuicao das classes de treino:")

    print(
        data["y_train"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print_split_summary(
        "VALIDACAO",
        data["validation_metadata"],
    )

    print_split_summary(
        "TESTE FINAL RESERVADO",
        data["test_metadata"],
    )

    print("\n" + "=" * 60)
    print("DIMENSOES DAS MATRIZES")
    print("=" * 60)

    for name in (
        "X_train",
        "X_validation",
        "X_test",
    ):
        print(f"{name}: {data[name].shape}")

    print("\nSobreposicao entre conjuntos: Nenhuma")
    print("Ordem cronologica: Aprovada")
    print("Variavel alvo separada: Sim")

    print("\nDivisao concluida com sucesso!")


if __name__ == "__main__":
    main()
