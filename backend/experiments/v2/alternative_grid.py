from itertools import product

from backend.experiments.v2.config import (
    RANDOM_STATE,
    N_JOBS,
)


def create_alternative_configurations():

    configurations = {}

    # EXTRA TREES

    for i, (depth, leaf, features) in enumerate(
        product(
            (3, 5, 7),
            (10, 25),
            (0.3, 0.6),
        ),
        start=1,
    ):

        configurations[f"et_v2_{i:03d}"] = {
            "algorithm": "extra_trees",
            "parameters": {
                "n_estimators": 300,
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "max_features": features,
                "random_state": RANDOM_STATE,
                "n_jobs": N_JOBS,
            },
        }

    # CATBOOST

    for i, (depth, rate, regularization) in enumerate(
        product(
            (3, 4, 5),
            (0.02, 0.05),
            (5, 15),
        ),
        start=1,
    ):

        configurations[f"cb_v2_{i:03d}"] = {
            "algorithm": "catboost",
            "parameters": {
                "iterations": 300,
                "depth": depth,
                "learning_rate": rate,
                "l2_leaf_reg": regularization,
                "loss_function": "MultiClass",
                "random_seed": RANDOM_STATE,
                "thread_count": N_JOBS,
                "verbose": False,
                "allow_writing_files": False,
            },
        }

    # XGBOOST

    for i, (depth, rate, regularization) in enumerate(
        product(
            (2, 3, 4),
            (0.02, 0.05),
            (5, 15),
        ),
        start=1,
    ):

        configurations[f"xgb_v2_{i:03d}"] = {
            "algorithm": "xgboost",
            "parameters": {
                "n_estimators": 250,
                "max_depth": depth,
                "learning_rate": rate,
                "reg_lambda": regularization,
                "min_child_weight": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",
                "tree_method": "hist",
                "random_state": RANDOM_STATE,
                "n_jobs": N_JOBS,
                "verbosity": 0,
            },
        }

    # LIGHTGBM

    for i, (depth, rate, regularization) in enumerate(
        product(
            (2, 3, 4),
            (0.02, 0.05),
            (5, 15),
        ),
        start=1,
    ):

        configurations[f"lgb_v2_{i:03d}"] = {
            "algorithm": "lightgbm",
            "parameters": {
                "n_estimators": 250,
                "max_depth": depth,
                "num_leaves": 2 ** depth,
                "learning_rate": rate,
                "reg_lambda": regularization,
                "min_child_samples": 30,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "objective": "multiclass",
                "num_class": 3,
                "random_state": RANDOM_STATE,
                "n_jobs": N_JOBS,
                "verbosity": -1,
            },
        }

    return configurations