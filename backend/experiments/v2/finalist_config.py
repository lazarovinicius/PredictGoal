from backend.experiments.v2.config import (
    DEVELOPMENT_SEASONS,
    VALIDATION_SEASON,
    RESERVED_SEASONS,
    RANDOM_STATE,
    N_JOBS,
)

from backend.experiments.v2.hyperparameter_grid import (
    create_parameter_configurations,
)

from backend.experiments.v2.alternative_grid import (
    create_alternative_configurations,
)


PROTOCOL_VERSION = "2.0.0"

FEATURE_CONFIGURATION = (
    "v1_plus_match_balance_and_poisson"
    "_and_team_strength_and_performance_trends"
)

EXPECTED_FEATURES = 356
EXPECTED_TRAIN_MATCHES = 2660
EXPECTED_VALIDATION_MATCHES = 380
EXPECTED_TEST_MATCHES = 760


RF_CONFIGURATIONS = create_parameter_configurations()

ALTERNATIVE_CONFIGURATIONS = (
    create_alternative_configurations()
)


FINALISTS = {
    "hybrid_rf_dc": {
        "architecture": "hybrid",
        "rf_model": "rf_v2_013",
        "dc_model": "dc_dynamic_0.0019_14d",
        "rf_weight": 0.40,
        "dc_weight": 0.60,
    },

    "dc_dynamic_0.0019_14d": {
        "architecture": "dynamic_dixon_coles",
        "decay": 0.0019,
        "refit_days": 14,
        "regularization": 0.01,
        "optimizer": "L-BFGS-B",
        "maxiter": 500,
        "ftol": 1e-10,
    },

    "hierarchical_et": {
        "architecture": "hierarchical",
        "candidate": "hierarchical_et",
    },

    "et_v2_004": {
        "architecture": "alternative",
        **ALTERNATIVE_CONFIGURATIONS["et_v2_004"],
    },

    "rf_v2_013": {
        "architecture": "random_forest",
        "parameters": RF_CONFIGURATIONS["rf_v2_013"],
    },

    "rf_v2_007": {
        "architecture": "random_forest",
        "parameters": RF_CONFIGURATIONS["rf_v2_007"],
    },
}


BASELINE = {
    "name": "dummy_prior",
    "strategy": "prior",
}


SELECTION_METRICS = (
    "log_loss",
    "brier_score",
    "accuracy",
    "f1_macro",
)


def create_finalist_protocol():

    return {
        "protocol_version": PROTOCOL_VERSION,
        "feature_configuration": FEATURE_CONFIGURATION,
        "expected_features": EXPECTED_FEATURES,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,

        "development_seasons": list(
            DEVELOPMENT_SEASONS
        ),

        "validation_season": VALIDATION_SEASON,

        "reserved_seasons": list(
            RESERVED_SEASONS
        ),

        "expected_train_matches": (
            EXPECTED_TRAIN_MATCHES
        ),

        "expected_validation_matches": (
            EXPECTED_VALIDATION_MATCHES
        ),

        "expected_test_matches": (
            EXPECTED_TEST_MATCHES
        ),

        "finalists": FINALISTS,
        "baseline": BASELINE,

        "selection_metrics": list(
            SELECTION_METRICS
        ),

        "additional_calibration": False,
        "previous_v1_test_exposure": True,
        "test_type": "retrospective_comparison",
        "prospective_evaluation_required": True,
    }