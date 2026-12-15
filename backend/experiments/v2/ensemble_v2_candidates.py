CANDIDATE_GROUPS = {
    "hyperparameter_search_predictions.csv": (
        "rf_v2_013",
        "rf_v2_007",
        "rf_v2_009",
    ),

    "alternative_search_predictions.csv": (
        "et_v2_004",
        "et_v2_002",
        "cb_v2_002",
        "xgb_v2_002",
        "lgb_v2_002",
    ),

    "dynamic_dc_predictions.csv": (
        "dc_dynamic_0.0019_14d",
        "dc_dynamic_0.0019_28d",
    ),
}


SELECTED_CANDIDATES = tuple(
    candidate
    for candidates in CANDIDATE_GROUPS.values()
    for candidate in candidates
)


BASELINE_WEIGHTS = {
    "rf_v2_013": 0.40,
    "dc_dynamic_0.0019_14d": 0.60,
}