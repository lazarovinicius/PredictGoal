from backend.experiments.v2.config import (
    REPORTS_DIR,
)

PROTOCOL_VERSION = "2.0.0-retrospective"

ORIGINAL_PROTOCOL_SHA256 = (
    "f4d34300a61461eb1c12281e9cb55eb8bc"
    "6accfdff39330834088ca0082cdc73"
)

SELECTED_CANDIDATE = "dc_dynamic_0.0019_14d"

BASELINE_CANDIDATE = "dummy_prior"

TEST_SEASONS = (
    "2024-25",
    "2025-26",
)

EXPECTED_TRAIN_MATCHES = 3040
EXPECTED_TEST_MATCHES = 760

EXPECTED_FEATURES = 356

TEST_TYPE = "retrospective_comparison"

ALLOW_MODEL_SELECTION = False
ALLOW_HYPERPARAMETER_TUNING = False

TEST_REPORTS_DIR = REPORTS_DIR / "retrospective"

TEST_PROTOCOL_FILE = (
    TEST_REPORTS_DIR / "test_protocol.json"
)

TEST_SIGNATURE_FILE = (
    TEST_REPORTS_DIR / "test_protocol.sha256"
)

TEST_METRICS_FILE = (
    TEST_REPORTS_DIR / "test_metrics.csv"
)

TEST_PREDICTIONS_FILE = (
    TEST_REPORTS_DIR / "test_predictions.csv"
)

TEST_SUMMARY_FILE = (
    TEST_REPORTS_DIR / "test_summary.json"
)

TEST_SEASON_METRICS_FILE = (
    TEST_REPORTS_DIR / "test_season_metrics.csv"
)