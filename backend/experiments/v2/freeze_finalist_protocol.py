import hashlib
import json

from importlib.metadata import version

from backend.experiments.v2.config import (
    DATASET_PATH,
    REPORTS_DIR,
    BASE_DIR,
)

from backend.experiments.v2.finalist_config import (
    create_finalist_protocol,
    FEATURE_CONFIGURATION,
)

from backend.experiments.v2.feature_combinations import (
    create_combined_configurations,
)

from backend.experiments.v2.hierarchical_models import (
    create_binary_model,
)


PROTOCOL_FILE = (
    REPORTS_DIR / "finalist_protocol.json"
)

SIGNATURE_FILE = (
    REPORTS_DIR / "finalist_protocol.sha256"
)


def calculate_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def collect_dataset_hashes():

    names = [
        "historical_matches.csv",
        "ml_dataset.csv",
        "ml_dataset_v2.csv",
        "ml_dataset_v2_validation.csv",
        "ml_dataset_v2_test.csv",
    ]

    return {
        name: calculate_sha256(
            DATASET_PATH.parent / name
        )
        for name in names
    }


def collect_source_hashes():

    directories = [
        BASE_DIR / "backend/features",
        BASE_DIR / "backend/experiments/v2",
    ]

    hashes = {}

    for directory in directories:

        for path in sorted(directory.rglob("*.py")):

            relative = path.relative_to(
                BASE_DIR
            ).as_posix()

            hashes[relative] = calculate_sha256(path)

    return hashes


def collect_versions():

    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "catboost",
        "xgboost",
        "lightgbm",
        "threadpoolctl",
    )

    return {
        package: version(package)
        for package in packages
    }

def build_protocol():

    protocol = create_finalist_protocol()

    features = create_combined_configurations()[
        FEATURE_CONFIGURATION
    ]

    if len(features) != 356:
        raise ValueError("Features invalidas.")

    if len(set(features)) != 356:
        raise ValueError("Features duplicadas.")

    hierarchical = create_binary_model(
        "hierarchical_et"
    )

    protocol.update({
        "feature_columns": list(features),
        "dataset_hashes": collect_dataset_hashes(),
        "source_hashes": collect_source_hashes(),
        "package_versions": collect_versions(),
        "hierarchical_effective_parameters": {
            "imputer": hierarchical.named_steps[
                "imputer"
            ].get_params(),
            "model": hierarchical.named_steps[
                "model"
            ].get_params(),
        },
        "evaluation_policy": {
            "ml_validation_training_matches": 2660,
            "ml_test_training_matches": 3040,
            "ml_update_during_evaluation": False,
            "dixon_coles_dynamic_update": True,
            "strict_previous_date": True,
            "same_day_results_allowed": False,
            "selection_primary_metric": "log_loss",
            "test_based_tuning_allowed": False,
        },
    })

    protocol["hierarchical_effective_parameters"][
        "imputer"
    ]["missing_values"] = "NaN"

    return protocol

def serialize_protocol(protocol):

    return json.dumps(
        protocol,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8")


def freeze_protocol():

    if PROTOCOL_FILE.exists() or SIGNATURE_FILE.exists():
        raise FileExistsError(
            "Ja existe um protocolo ou assinatura."
        )

    protocol = build_protocol()

    content = serialize_protocol(protocol)

    signature = hashlib.sha256(
        content
    ).hexdigest()

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROTOCOL_FILE.write_bytes(content)

    SIGNATURE_FILE.write_text(
        signature + "\n",
        encoding="utf-8",
    )

    print("[OK] Protocolo congelado")
    print("Arquivo:", PROTOCOL_FILE)
    print("SHA-256:", signature)

    return signature

def verify_frozen_protocol():

    if not PROTOCOL_FILE.exists():
        raise FileNotFoundError(
            "Protocolo congelado nao encontrado."
        )

    if not SIGNATURE_FILE.exists():
        raise FileNotFoundError(
            "Assinatura nao encontrada."
        )

    expected_signature = (
        SIGNATURE_FILE.read_text(
            encoding="utf-8"
        ).strip()
    )

    actual_signature = calculate_sha256(
        PROTOCOL_FILE
    )

    if actual_signature != expected_signature:
        raise ValueError(
            "Protocolo alterado."
        )

    frozen = json.loads(
        PROTOCOL_FILE.read_text(
            encoding="utf-8"
        )
    )

    current = build_protocol()

    if serialize_protocol(frozen) != serialize_protocol(current):

        differences = sorted(
            key
            for key in set(frozen) | set(current)
            if frozen.get(key) != current.get(key)
        )

        raise ValueError(
            f"Protocolo incompatível: {differences}"
        )

    print("[OK] Assinatura do protocolo")
    print("[OK] Integridade dos datasets")
    print("[OK] Integridade do codigo")
    print("[OK] Versoes das dependencias")
    print("[OK] Configuracoes dos finalistas")

    return frozen