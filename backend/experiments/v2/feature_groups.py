import pandas as pd

from backend.experiments.v2.config import (
    DATASET_PATH,
    METADATA_COLUMNS,
)

from backend.experiments.v2.build_dataset import (
    OUTPUT_FILE,
)


def get_feature_groups():

    v1 = pd.read_csv(DATASET_PATH, nrows=0)
    v2 = pd.read_csv(OUTPUT_FILE, nrows=0)

    original = [
        c for c in v1.columns
        if c not in METADATA_COLUMNS
    ]

    advanced = [
        c for c in v2.columns
        if c not in v1.columns
    ]

    prefixes = {
        "weighted_form": (
            "home_weighted_",
            "away_weighted_",
        ),
        "team_strength": (
            "strength_",
            "home_strength_",
            "away_strength_",
        ),
        "poisson": (
            "poisson_",
        ),
        "performance_trends": (
            "home_trend_",
            "away_trend_",
        ),
        "opponent_strength": (
            "home_opponent_",
            "away_opponent_",
        ),
        "match_balance": (
            "balance_",
        ),
    }

    expected = {
        "weighted_form": 60,
        "team_strength": 17,
        "poisson": 17,
        "performance_trends": 48,
        "opponent_strength": 72,
        "match_balance": 29,
    }

    groups = {
        "original": original,
    }

    for name, group_prefixes in prefixes.items():

        columns = [
            c for c in advanced
            if c.startswith(group_prefixes)
        ]

        if len(columns) != expected[name]:
            raise ValueError(
                f"Grupo incorreto: {name}"
            )

        groups[name] = columns

    combined = [
        c for columns in groups.values()
        for c in columns
    ]

    if len(combined) != 488:
        raise ValueError("Total incorreto.")

    if len(set(combined)) != 488:
        raise ValueError("Features duplicadas.")

    if set(combined) != (
        set(v2.columns) - set(METADATA_COLUMNS)
    ):
        raise ValueError("Features divergentes.")

    return groups


def create_feature_configurations():

    groups = get_feature_groups()

    original = groups["original"]

    configurations = {
        "v1_baseline": original.copy(),
    }

    for name, columns in groups.items():

        if name == "original":
            continue

        configurations[
            f"v1_plus_{name}"
        ] = original + columns

    configurations["v2_all_features"] = [
        c for columns in groups.values()
        for c in columns
    ]

    return configurations