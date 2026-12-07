from backend.collectors.openfootball import (
    BASE_DIR,
    CONFIG,
)


# ==========================================================
# CAMINHOS DO PROJETO
# ==========================================================

DATA_DIR = (
    BASE_DIR
    / CONFIG.get(
        "DATA_PROCESSED_DIR",
        "data/processed",
    )
    / "premier_league"
)

DATASET_PATH = DATA_DIR / "ml_dataset.csv"

MODELS_DIR = (
    BASE_DIR
    / CONFIG.get("MODELS_DIR", "models")
    / "premier_league"
)

REPORTS_DIR = MODELS_DIR / "reports"

MODEL_PATH = MODELS_DIR / "random_forest.joblib"


# ==========================================================
# CONFIGURACOES GERAIS
# ==========================================================

RANDOM_STATE = int(
    CONFIG.get("RANDOM_STATE", 42)
)

EXPECTED_FEATURES = 245

EXPECTED_MATCHES = 3800

TARGET_COLUMN = "target"


# ==========================================================
# DIVISAO CRONOLOGICA
# ==========================================================

TRAIN_SEASONS = (
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
)

VALIDATION_SEASONS = (
    "2023-24",
)

TEST_SEASONS = (
    "2024-25",
    "2025-26",
)

WARMUP_SEASON = "2016-17"


# ==========================================================
# METADADOS
# ==========================================================

METADATA_COLUMNS = [
    "match_id",
    "season",
    "date",
    "round",
    "home_team",
    "away_team",
    "target",
]


# ==========================================================
# CLASSES DO MODELO
# ==========================================================

CLASS_LABELS = {
    0: "away_win",
    1: "draw",
    2: "home_win",
}

CLASS_NAMES_PT = {
    0: "Vitoria do visitante",
    1: "Empate",
    2: "Vitoria do mandante",
}

CLASS_ORDER = [0, 1, 2]


# ==========================================================
# CONFIGURACOES DO RANDOM FOREST
# ==========================================================

RANDOM_FOREST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ==========================================================
# PRE-PROCESSAMENTO
# ==========================================================

IMPUTATION_STRATEGY = "median"

ADD_MISSING_INDICATORS = True
