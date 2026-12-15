from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
)

from sklearn.linear_model import LogisticRegression

from catboost import CatBoostClassifier

from backend.experiments.v2.config import (
    RANDOM_STATE,
    N_JOBS,
)

from backend.experiments.v2.candidate_models import (
    create_pipeline,
)


HIERARCHICAL_CANDIDATES = (
    "hierarchical_rf",
    "hierarchical_et",
    "hierarchical_lr",
    "hierarchical_cb",
)


def create_binary_model(candidate):

    if candidate == "hierarchical_rf":

        return create_pipeline(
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

    if candidate == "hierarchical_et":

        return create_pipeline(
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=3,
                min_samples_leaf=25,
                max_features=0.6,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            )
        )

    if candidate == "hierarchical_lr":

        return create_pipeline(
            LogisticRegression(
                C=0.01,
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
            scale=True,
        )

    if candidate == "hierarchical_cb":

        return CatBoostClassifier(
            iterations=300,
            depth=3,
            learning_rate=0.02,
            l2_leaf_reg=15,
            loss_function="Logloss",
            random_seed=RANDOM_STATE,
            thread_count=N_JOBS,
            verbose=False,
            allow_writing_files=False,
        )

    raise ValueError(
        f"Candidato desconhecido: {candidate}"
    )


def create_hierarchical_models(candidate):

    return {
        "draw_model": create_binary_model(candidate),
        "winner_model": create_binary_model(candidate),
    }