import time

import numpy as np
import pandas as pd

from backend.features.build_features import (
    load_matches,
    update_daily_ratings,
)

from backend.experiments.v2.config import (
    DATASET_PATH,
    METADATA_COLUMNS,
    DEVELOPMENT_SEASONS,
    VALIDATION_SEASON,
    RESERVED_SEASONS,
)

from backend.experiments.v2.features.opponent_strength import (
    build_elo_history,
)

from backend.experiments.v2.features.feature_builder import (
    build_advanced_features,
)

from backend.experiments.v2.finalist_config import (
    FEATURE_CONFIGURATION,
)

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)


DATA_DIR = DATASET_PATH.parent

EXPERIMENTAL_FILE = (
    DATA_DIR / "ml_dataset_v2.csv"
)

VALIDATION_FILE = (
    DATA_DIR / "ml_dataset_v2_validation.csv"
)

TEST_FILE = (
    DATA_DIR / "ml_dataset_v2_test.csv"
)


def load_data():

    matches = load_matches()

    original = pd.read_csv(DATASET_PATH)

    seasons = (
        list(DEVELOPMENT_SEASONS)
        + [VALIDATION_SEASON]
        + list(RESERVED_SEASONS)
    )

    for dataset in (matches, original):

        dataset["date"] = pd.to_datetime(
            dataset["date"]
        ).dt.normalize()

        if len(dataset) != 3800:
            raise ValueError("Total de partidas invalido.")

        if set(dataset["season"]) != set(seasons):
            raise ValueError("Temporadas invalidas.")

        if not dataset.groupby("season").size().eq(380).all():
            raise ValueError("Temporada incompleta.")

        if dataset["match_id"].duplicated().any():
            raise ValueError("Partidas duplicadas.")

    if set(matches["match_id"]) != set(original["match_id"]):
        raise ValueError("Identificadores divergentes.")

    matches = matches.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    original = original.set_index("match_id")

    return matches, original


def generate_features(matches, original):

    elo_history = build_elo_history(matches)

    ratings = {}
    records = []

    start = time.perf_counter()

    for date, daily in matches.groupby("date", sort=True):

        history = matches.loc[
            matches["date"] < date
        ]

        previous_elo = elo_history.loc[
            elo_history["date"] < date
        ]

        snapshot = ratings.copy()

        for match in daily.itertuples(index=False):

            base = original.loc[
                match.match_id
            ].to_dict()

            for column in METADATA_COLUMNS:

                if column == "match_id":
                    continue

                if base[column] != getattr(match, column):
                    raise ValueError(
                        f"Metadado divergente: {column}"
                    )

            advanced = build_advanced_features(
                history,
                previous_elo,
                match.home_team,
                match.away_team,
                date,
                ratings=snapshot,
            )

            if set(base) & set(advanced):
                raise ValueError("Features duplicadas.")

            records.append({
                "match_id": match.match_id,
                **base,
                **advanced,
            })

            processed = len(records)

            if processed % 100 == 0:

                elapsed = time.perf_counter() - start

                print(
                    f"{processed}/3800 | "
                    f"{processed / 3800 * 100:.2f}% | "
                    f"Tempo: {elapsed:.1f}s",
                    flush=True,
                )

        update_daily_ratings(ratings, daily)

    return pd.DataFrame(records)

def validate_and_split(dataset):

    if len(dataset) != 3800:
        raise ValueError("Quantidade de partidas invalida.")

    if dataset["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    if dataset.columns.duplicated().any():
        raise ValueError("Colunas duplicadas.")

    features = [
        column
        for column in dataset.columns
        if column not in METADATA_COLUMNS
    ]

    if len(features) != 488:
        raise ValueError("Quantidade de features invalida.")

    selected_features = create_combined_configurations()[
        FEATURE_CONFIGURATION
    ]

    if len(selected_features) != 356:
        raise ValueError("Selecao de features invalida.")

    if not set(selected_features).issubset(features):
        raise ValueError("Features selecionadas ausentes.")

    dataset = dataset[
        METADATA_COLUMNS + features
    ]

    if dataset[METADATA_COLUMNS].isna().any().any():
        raise ValueError("Metadados ausentes.")

    values = dataset[features].to_numpy(dtype=float)

    if np.isinf(values).any():
        raise ValueError("Valores infinitos.")

    development = dataset[
        dataset["season"].isin(DEVELOPMENT_SEASONS)
    ].copy()

    validation = dataset[
        dataset["season"] == VALIDATION_SEASON
    ].copy()

    test = dataset[
        dataset["season"].isin(RESERVED_SEASONS)
    ].copy()

    if len(development) != 2660:
        raise ValueError("Desenvolvimento invalido.")

    if len(validation) != 380:
        raise ValueError("Validacao invalida.")

    if len(test) != 760:
        raise ValueError("Teste invalido.")

    if not (
        development["date"].max()
        < validation["date"].min()
        <= validation["date"].max()
        < test["date"].min()
    ):
        raise ValueError("Separacao temporal invalida.")

    print("[OK] Estrutura dos datasets")
    print("[OK] Separacao temporal")
    print("[OK] 488 features disponiveis")
    print("[OK] 356 features selecionadas")

    return development, validation, test

def compare_experimental(development):

    experimental = pd.read_csv(EXPERIMENTAL_FILE)

    experimental["date"] = pd.to_datetime(
        experimental["date"]
    ).dt.normalize()

    if set(experimental.columns) != set(development.columns):
        raise ValueError("Colunas experimentais divergentes.")

    experimental = experimental.sort_values(
        "match_id"
    ).reset_index(drop=True)

    development = development.sort_values(
        "match_id"
    ).reset_index(drop=True)

    development = development[experimental.columns]

    pd.testing.assert_frame_equal(
        experimental,
        development,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    print("[OK] Dataset experimental preservado")
    print("[OK] 2660 partidas comparadas")
    print("[OK] Nenhuma divergencia acima da tolerancia")

def main():

    start = time.perf_counter()

    print("=" * 60)
    print("PREDICTGOAL - DATASETS FINALISTAS V2")
    print("=" * 60)

    matches, original = load_data()

    dataset = generate_features(
        matches,
        original,
    )

    development, validation, test = (
        validate_and_split(dataset)
    )

    compare_experimental(development)

    validation.to_csv(
        VALIDATION_FILE,
        index=False,
    )

    test.to_csv(
        TEST_FILE,
        index=False,
    )

    print()
    print("=" * 60)
    print("DATASETS GERADOS COM SUCESSO")
    print("=" * 60)

    print("Desenvolvimento:", development.shape)
    print("Validacao:", validation.shape)
    print("Teste:", test.shape)

    print("Arquivo:", VALIDATION_FILE)
    print("Arquivo:", TEST_FILE)

    print(
        f"Tempo total: "
        f"{time.perf_counter() - start:.2f}s"
    )


if __name__ == "__main__":
    main()