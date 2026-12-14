from itertools import product

from backend.experiments.v2.config import (
    RANDOM_STATE,
    N_JOBS,
)


PARAMETER_GRID = {
    "max_depth": (3, 4, 5, 6),
    "min_samples_leaf": (10, 20, 30),
    "max_features": (0.2, 0.3, 0.5),
    "class_weight": (None, "balanced"),
}


def create_parameter_configurations():

    configurations = {}

    combinations = product(
        PARAMETER_GRID["max_depth"],
        PARAMETER_GRID["min_samples_leaf"],
        PARAMETER_GRID["max_features"],
        PARAMETER_GRID["class_weight"],
    )

    for index, values in enumerate(
        combinations, start=1
    ):

        depth, leaf, features, weight = values

        name = f"rf_v2_{index:03d}"

        configurations[name] = {
            "n_estimators": 300,
            "max_depth": depth,
            "min_samples_split": 10,
            "min_samples_leaf": leaf,
            "max_features": features,
            "class_weight": weight,
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS,
        }

    if len(configurations) != 72:
        raise ValueError(
            "Quantidade incorreta de configuracoes."
        )

    return configurations