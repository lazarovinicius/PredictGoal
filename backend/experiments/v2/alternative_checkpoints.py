import hashlib
import json
from importlib.metadata import version

from backend.experiments.v2.config import REPORTS_DIR


CHECKPOINT_DIR = REPORTS_DIR / "alternative_checkpoints"


def create_signature(
    dataset_path,
    feature_columns,
    configurations,
    seasons,
):

    payload = {
        "dataset_sha256": hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest(),
        "features": list(feature_columns),
        "configurations": configurations,
        "seasons": list(seasons),
        "versions": {
            package: version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "catboost",
                "xgboost",
                "lightgbm",
                "scipy",
            )
        },
        "checkpoint_version": 1,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


def get_checkpoint_path(configuration, season):

    return CHECKPOINT_DIR / (
        f"{configuration}_{season}.json"
    )


def load_checkpoint(
    configuration,
    season,
    signature,
):

    path = get_checkpoint_path(
        configuration,
        season,
    )

    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    if checkpoint["signature"] != signature:
        raise ValueError(
            f"Checkpoint incompatível: {path.name}"
        )

    return checkpoint


def save_checkpoint(
    configuration,
    season,
    signature,
    metrics,
    predictions,
):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = get_checkpoint_path(
        configuration,
        season,
    )

    temporary_path = path.with_suffix(".tmp")

    payload = {
        "signature": signature,
        "metrics": metrics,
        "predictions": predictions,
    }

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            allow_nan=False,
        )

    temporary_path.replace(path)

    return path