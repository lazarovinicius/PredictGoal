import argparse
import time

import numpy as np
import pandas as pd

from backend.features.build_features import load_matches

from backend.features.elo_rating import update_ratings

from backend.experiments.v2.config import (
    DATASET_PATH,
    DEVELOPMENT_SEASONS,
    METADATA_COLUMNS,
)

from backend.experiments.v2.features.opponent_strength import (
    build_elo_history,
)

from backend.experiments.v2.features.feature_builder import (
    build_advanced_features,
)


OUTPUT_FILE = DATASET_PATH.parent / "ml_dataset_v2.csv"

EXPECTED_MATCHES = 2660
EXPECTED_FEATURES = 488
EXPECTED_COLUMNS = 495


def build_dataset(limit=None):

    start = time.perf_counter()

    matches = load_matches()

    matches = matches[
        matches["season"].isin(DEVELOPMENT_SEASONS)
    ].copy()

    matches["date"] = pd.to_datetime(
        matches["date"]
    ).dt.normalize()

    matches = matches.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    original = pd.read_csv(DATASET_PATH)

    original = original[
        original["season"].isin(DEVELOPMENT_SEASONS)
    ].copy()

    original["date"] = pd.to_datetime(
        original["date"]
    ).dt.normalize()

    if len(matches) != EXPECTED_MATCHES:
        raise ValueError("Historico incorreto.")

    if len(original) != EXPECTED_MATCHES:
        raise ValueError("Dataset V1 incorreto.")

    if matches["match_id"].duplicated().any():
        raise ValueError("Historico duplicado.")

    if original["match_id"].duplicated().any():
        raise ValueError("Dataset V1 duplicado.")

    if set(matches["match_id"]) != set(original["match_id"]):
        raise ValueError("Partidas divergentes.")

    original = original.set_index("match_id")

    elo_history = build_elo_history(matches)

    selected = (
        matches.head(limit)
        if limit is not None
        else matches
    )

    total = len(selected)

    ratings = {}
    records = []

    print("=" * 60)
    print("PREDICTGOAL - DATASET EXPERIMENTAL V2")
    print("=" * 60)
    print(f"Partidas: {total}")
    print(f"Features esperadas: {EXPECTED_FEATURES}")
    print()

    for date, daily in selected.groupby(
        "date", sort=True
    ):

        snapshot = ratings.copy()

        for match in daily.itertuples(index=False):

            base = original.loc[
                match.match_id
            ].to_dict()

            for column in (
                "season",
                "date",
                "round",
                "home_team",
                "away_team",
                "target",
            ):
                if base[column] != getattr(match, column):
                    raise ValueError(
                        f"Metadado divergente: {column}"
                    )

            advanced = build_advanced_features(
                matches,
                elo_history,
                match.home_team,
                match.away_team,
                date,
                ratings=snapshot,
            )

            if set(base) & set(advanced):
                raise ValueError(
                    "Features duplicadas."
                )

            record = {
                "match_id": match.match_id,
                **base,
                **advanced,
            }

            records.append(record)

            processed = len(records)

            if processed % 50 == 0 or processed == total:

                elapsed = time.perf_counter() - start

                percentage = processed / total * 100

                remaining = (
                    elapsed / processed
                ) * (total - processed)

                print(
                    f"{processed}/{total} | "
                    f"{percentage:.2f}% | "
                    f"Decorrido: {elapsed:.1f}s | "
                    f"Restante: {remaining:.1f}s"
                )

        for match in daily.itertuples(index=False):

            home_elo = ratings.get(
                match.home_team, 1500.0
            )

            away_elo = ratings.get(
                match.away_team, 1500.0
            )

            new_home, new_away = update_ratings(
                home_elo,
                away_elo,
                match.home_goals,
                match.away_goals,
            )

            ratings[match.home_team] = new_home
            ratings[match.away_team] = new_away

    dataset = pd.DataFrame(records)

    feature_columns = [
        column
        for column in dataset.columns
        if column not in METADATA_COLUMNS
    ]

    dataset = dataset[
        METADATA_COLUMNS + feature_columns
    ]

    if len(dataset) != total:
        raise ValueError("Quantidade de linhas invalida.")

    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError("Quantidade de features invalida.")

    if len(dataset.columns) != EXPECTED_COLUMNS:
        raise ValueError("Quantidade de colunas invalida.")

    if dataset["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    if dataset[METADATA_COLUMNS].isna().any().any():
        raise ValueError("Metadados ausentes.")

    values = dataset[feature_columns].to_numpy(
        dtype=float
    )

    if np.isinf(values).any():
        raise ValueError("Valores infinitos.")

    missing = int(np.isnan(values).sum())

    completeness = (
        1 - missing / values.size
    ) * 100

    output = (
        OUTPUT_FILE.with_name("ml_dataset_v2_sample.csv")
        if limit is not None
        else OUTPUT_FILE
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(output, index=False)

    elapsed = time.perf_counter() - start

    print()
    print("=" * 60)
    print("DATASET V2 GERADO COM SUCESSO")
    print("=" * 60)
    print(f"Partidas: {len(dataset)}")
    print(f"Colunas: {len(dataset.columns)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Valores ausentes: {missing}")
    print(f"Completude: {completeness:.2f}%")
    print(f"Valores infinitos: 0")
    print(f"Tempo total: {elapsed:.2f}s")
    print(f"Arquivo: {output}")

    return dataset


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None:
        if not 1 <= args.limit <= EXPECTED_MATCHES:
            parser.error("Limite invalido.")

    build_dataset(limit=args.limit)