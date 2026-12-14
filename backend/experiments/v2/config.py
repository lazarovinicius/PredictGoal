from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "premier_league"
    / "ml_dataset.csv"
)

EXPERIMENT_DIR = (
    BASE_DIR
    / "models"
    / "premier_league"
    / "v2"
)

REPORTS_DIR = EXPERIMENT_DIR / "reports"

RANDOM_STATE = 42
N_JOBS = 4

EXPECTED_FEATURES = 245
EXPECTED_MATCHES = 3800

TARGET_COLUMN = "target"

CLASS_ORDER = [0, 1, 2]

CLASS_NAMES = {
    0: "Vitória do visitante",
    1: "Empate",
    2: "Vitória do mandante",
}

METADATA_COLUMNS = [
    "match_id",
    "season",
    "date",
    "round",
    "home_team",
    "away_team",
    "target",
]

DEVELOPMENT_SEASONS = [
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
]

CV_VALIDATION_SEASONS = [
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
]

VALIDATION_SEASON = "2023-24"

RESERVED_SEASONS = [
    "2024-25",
    "2025-26",
]

PRIMARY_METRIC = "log_loss"

REFERENCE_METRICS = {
    "accuracy": 0.5092105263157894,
    "f1_macro": 0.381071,
    "log_loss": 1.0163945939065246,
    "brier_score": 0.6099120377288728,
    "draw_recall": 0.0,
}

EXPERIMENTAL_ACCURACY_TARGET = 0.55
AMBITIOUS_ACCURACY_TARGET = 0.58