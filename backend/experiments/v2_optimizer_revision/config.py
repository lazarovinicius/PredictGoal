from backend.experiments.v2_retrospective.config import *

PROTOCOL_VERSION = "2.0.1-retrospective"

ORIGINAL_TEST_PROTOCOL_SHA256 = (
    "dee3447c3c0f23f374ec87e6c2bdb0e1f0"
    "ba19bb26acbf05af73128e6ef7696b"
)

ORIGINAL_MAXFUN = 15000
REVISED_MAXFUN = 100000

REVISION_REASON = (
    "L-BFGS-B function evaluation limit exceeded"
)

TEST_REPORTS_DIR = REPORTS_DIR / "optimizer_revision"

EQUIVALENCE_FILE = (
    TEST_REPORTS_DIR / "validation_equivalence.json"
)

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