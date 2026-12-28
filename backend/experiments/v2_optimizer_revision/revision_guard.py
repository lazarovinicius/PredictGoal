import json

from backend.experiments.v2.freeze_finalist_protocol import (
    calculate_sha256,
)

from backend.experiments.v2_retrospective.freeze_test_protocol import (
    verify_test_protocol,
)

from backend.experiments.v2_retrospective.config import (
    TEST_PROTOCOL_FILE as ORIGINAL_PROTOCOL_FILE,
)

from backend.experiments.v2_optimizer_revision.config import (
    EQUIVALENCE_FILE,
    ORIGINAL_TEST_PROTOCOL_SHA256,
    ORIGINAL_MAXFUN,
    REVISED_MAXFUN,
    SELECTED_CANDIDATE,
)


def verify_revision():

    original = verify_test_protocol()

    if (
        calculate_sha256(ORIGINAL_PROTOCOL_FILE)
        != ORIGINAL_TEST_PROTOCOL_SHA256
    ):
        raise ValueError("Protocolo original divergente.")

    if not EQUIVALENCE_FILE.exists():
        raise FileNotFoundError(
            "Relatorio de equivalencia ausente."
        )

    report = json.loads(
        EQUIVALENCE_FILE.read_text(encoding="utf-8")
    )

    expected = {
        "revision": "2.0.1",
        "candidate": SELECTED_CANDIDATE,
        "validation_season": "2023-24",
        "matches": 380,
        "refits": 18,
        "original_maxfun": ORIGINAL_MAXFUN,
        "revised_maxfun": REVISED_MAXFUN,
        "maxiter": 500,
        "ftol": 1e-10,
        "tolerance": 1e-10,
        "equivalent": True,
        "same_classes": True,
        "same_cutoffs": True,
        "test_completed": False,
        "hyperparameter_search": False,
    }

    for key, value in expected.items():

        if report.get(key) != value:
            raise ValueError(
                f"Configuracao divergente: {key}"
            )

    if not (
        0 <= report["maximum_difference"] <= 1e-10
    ):
        raise ValueError("Equivalencia invalida.")

    if (
        report["original_metrics"]
        != report["revised_metrics"]
    ):
        raise ValueError("Metricas divergentes.")

    if (
        report["original_predictions_sha256"]
        != original["validation_predictions_sha256"]
    ):
        raise ValueError(
            "Previsoes de referencia divergentes."
        )

    print("[OK] Protocolo retrospectivo original preservado")
    print("[OK] Relatorio de equivalencia aprovado")
    print("[OK] Metricas originais preservadas")
    print("[OK] Revisao computacional autorizada")

    return report