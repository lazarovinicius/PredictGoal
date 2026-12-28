import hashlib
import json

from pathlib import Path

from backend.experiments.v2.config import BASE_DIR

from backend.experiments.v2.freeze_finalist_protocol import (
    calculate_sha256,
)

from backend.experiments.v2_optimizer_revision.config import *

from backend.experiments.v2_optimizer_revision.revision_guard import (
    verify_revision,
)


def build_revision_protocol():

    report = verify_revision()

    source_directory = Path(__file__).resolve().parent

    source_hashes = {
        path.relative_to(BASE_DIR).as_posix():
        calculate_sha256(path)
        for path in sorted(source_directory.rglob("*.py"))
    }

    return {
        "protocol_version": PROTOCOL_VERSION,
        "original_protocol_sha256": ORIGINAL_PROTOCOL_SHA256,
        "original_test_protocol_sha256": ORIGINAL_TEST_PROTOCOL_SHA256,
        "revision_reason": REVISION_REASON,
        "selected_candidate": SELECTED_CANDIDATE,
        "baseline_candidate": BASELINE_CANDIDATE,
        "test_type": TEST_TYPE,
        "test_seasons": list(TEST_SEASONS),
        "initial_training_matches": EXPECTED_TRAIN_MATCHES,
        "expected_test_matches": EXPECTED_TEST_MATCHES,
        "expected_features": EXPECTED_FEATURES,
        "original_maxfun": ORIGINAL_MAXFUN,
        "revised_maxfun": REVISED_MAXFUN,
        "maxiter": 500,
        "ftol": 1e-10,
        "decay": 0.0019,
        "regularization": 0.01,
        "refit_days": 14,
        "validation_equivalent": report["equivalent"],
        "validation_maximum_difference": report["maximum_difference"],
        "equivalence_sha256": calculate_sha256(EQUIVALENCE_FILE),
        "allow_model_selection": False,
        "allow_hyperparameter_tuning": False,
        "previous_test_attempt_failed": True,
        "previous_test_metrics_produced": False,
        "previous_v1_test_exposure": True,
        "prospective_evaluation_required": True,
        "strict_previous_date": True,
        "same_day_results_allowed": False,
        "primary_metric": "log_loss",
        "source_hashes": source_hashes,
    }

def serialize_revision_protocol(protocol):

    return json.dumps(
        protocol,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def freeze_revision_protocol():

    if TEST_PROTOCOL_FILE.exists() or TEST_SIGNATURE_FILE.exists():
        raise FileExistsError(
            "Protocolo revisado ja existente."
        )

    protocol = build_revision_protocol()

    content = serialize_revision_protocol(protocol)

    signature = hashlib.sha256(content).hexdigest()

    TEST_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TEST_PROTOCOL_FILE.open("xb") as file:
        file.write(content)

    with TEST_SIGNATURE_FILE.open("x", encoding="utf-8") as file:
        file.write(signature + "\n")

    print("[OK] Protocolo revisado congelado")
    print("SHA-256:", signature)

    return signature

def verify_revision_protocol():

    if not TEST_PROTOCOL_FILE.exists():
        raise FileNotFoundError(
            "Protocolo revisado ausente."
        )

    if not TEST_SIGNATURE_FILE.exists():
        raise FileNotFoundError(
            "Assinatura revisada ausente."
        )

    frozen = TEST_PROTOCOL_FILE.read_bytes()

    expected_signature = TEST_SIGNATURE_FILE.read_text(
        encoding="utf-8"
    ).strip()

    actual_signature = hashlib.sha256(
        frozen
    ).hexdigest()

    if actual_signature != expected_signature:
        raise ValueError("Assinatura revisada invalida.")

    current = serialize_revision_protocol(
        build_revision_protocol()
    )

    if frozen != current:
        raise ValueError(
            "Protocolo revisado divergente."
        )

    print("[OK] Assinatura revisada")
    print("[OK] Integridade do codigo revisado")
    print("[OK] Equivalencia preservada")
    print("[OK] Configuracoes revisadas preservadas")

    return json.loads(frozen)