from sklearn.ensemble import ExtraTreesClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from backend.experiments.v2.candidate_models import (
    create_pipeline,
)


def create_alternative_model(configuration):

    algorithm = configuration["algorithm"]

    parameters = configuration["parameters"].copy()

    if algorithm == "extra_trees":

        model = ExtraTreesClassifier(
            **parameters
        )

        return create_pipeline(model)

    if algorithm == "catboost":

        return CatBoostClassifier(
            **parameters
        )

    if algorithm == "xgboost":

        return XGBClassifier(
            **parameters
        )

    if algorithm == "lightgbm":

        return LGBMClassifier(
            **parameters
        )

    raise ValueError(
        f"Algoritmo desconhecido: {algorithm}"
    )