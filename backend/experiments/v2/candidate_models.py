from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from backend.experiments.v2.config import (
    RANDOM_STATE,
    N_JOBS,
)


def create_pipeline(model, scale=False):
    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            ),
        )
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(("model", model))

    return Pipeline(steps)


def create_candidate_models():
    models = {}

    models["random_forest_v1"] = create_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_split=10,
            min_samples_leaf=20,
            max_features=0.3,
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )
    )

    models["logistic_regression"] = create_pipeline(
        LogisticRegression(
            max_iter=3000,
            C=1.0,
            random_state=RANDOM_STATE,
        ),
        scale=True,
    )

    models["extra_trees"] = create_pipeline(
        ExtraTreesClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=15,
            max_features=0.5,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )
    )

    models["xgboost"] = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=0,
    )

    models["lightgbm"] = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=-1,
    )

    models["catboost"] = CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.03,
        loss_function="MultiClass",
        l2_leaf_reg=5.0,
        random_seed=RANDOM_STATE,
        thread_count=N_JOBS,
        verbose=False,
        allow_writing_files=False,
    )

    models["hist_gradient_boosting"] = (
        HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_depth=4,
            min_samples_leaf=30,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
    )

    return models