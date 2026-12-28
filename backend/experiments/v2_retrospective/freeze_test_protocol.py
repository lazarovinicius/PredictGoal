import hashlib
import json

from pathlib import Path

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.finalist_config import FINALISTS

from backend.experiments.v2.freeze_finalist_protocol import (
    calculate_sha256,
)

from backend.experiments.v2_retrospective.config import *

from backend.experiments.v2_retrospective.selection_guard import (
    verify_original_selection,
)


def build_test_protocol():

    selection = verify_original_selection()

    source_dir = Path(__file__).resolve().parent

    source_hashes = {
        path.relative_to(source_dir).as_posix():
        calculate_sha256(path)
        for path in sorted(source_dir.rglob("*.py"))
    }

    return {
        "protocol_version": PROTOCOL_VERSION,
        "original_protocol_sha256": ORIGINAL_PROTOCOL_SHA256,
        "test_type": TEST_TYPE,
        "selected_candidate": SELECTED_CANDIDATE,
        "selected_configuration": FINALISTS[SELECTED_CANDIDATE],
        "baseline_candidate": BASELINE_CANDIDATE,
        "test_seasons": list(TEST_SEASONS),
        "initial_training_matches": EXPECTED_TRAIN_MATCHES,
        "expected_test_matches": EXPECTED_TEST_MATCHES,
        "expected_features": EXPECTED_FEATURES,
        "allow_model_selection": ALLOW_MODEL_SELECTION,
        "allow_hyperparameter_tuning": ALLOW_HYPERPARAMETER_TUNING,
        "previous_v1_test_exposure": True,
        "prospective_evaluation_required": True,
        "strict_previous_date": True,
        "same_day_results_allowed": False,
        "dynamic_dixon_coles_update": True,
        "baseline_dynamic_update": False,
        "primary_metric": "log_loss",
        "validation_summary_sha256": calculate_sha256(
            REPORTS_DIR / "finalist_validation_summary.json"
        ),
        "validation_ranking_sha256": selection["ranking_sha256"],
        "validation_predictions_sha256": selection["predictions_sha256"],
        "source_hashes": source_hashes,
    }


def serialize_test_protocol(protocol):

    return json.dumps(
        protocol,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

def freeze_test_protocol():

    if TEST_PROTOCOL_FILE.exists() or TEST_SIGNATURE_FILE.exists():
        raise FileExistsError(
            "Protocolo retrospectivo ja existente."
        )

    protocol = build_test_protocol()

    content = serialize_test_protocol(protocol)

    signature = hashlib.sha256(content).hexdigest()

    TEST_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TEST_PROTOCOL_FILE.write_bytes(content)

    TEST_SIGNATURE_FILE.write_text(
        signature + "\n",
        encoding="utf-8",
    )

    print("[OK] Protocolo retrospectivo congelado")
    print("SHA-256:", signature)

    return signature

def verify_test_protocol():

    if not TEST_PROTOCOL_FILE.exists():
        raise FileNotFoundError(
            "Protocolo retrospectivo inexistente."
        )

    if not TEST_SIGNATURE_FILE.exists():
        raise FileNotFoundError(
            "Assinatura retrospectiva inexistente."
        )

    expected = TEST_SIGNATURE_FILE.read_text(
        encoding="utf-8"
    ).strip()

    actual = calculate_sha256(TEST_PROTOCOL_FILE)

    if actual != expected:
        raise ValueError("Assinatura retrospectiva divergente.")

    frozen = TEST_PROTOCOL_FILE.read_bytes()

    current = serialize_test_protocol(
        build_test_protocol()
    )

    if frozen != current:
        raise ValueError(
            "Configuracoes retrospectivas alteradas."
        )

    print("[OK] Assinatura retrospectiva")
    print("[OK] Integridade do codigo complementar")
    print("[OK] Configuracoes do teste preservadas")

    return json.loads(frozen)