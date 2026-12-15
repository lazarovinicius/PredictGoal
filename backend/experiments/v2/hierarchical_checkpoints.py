import json

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.alternative_checkpoints import (
    create_signature as create_base_signature,
)


CHECKPOINT_DIR = REPORTS_DIR / "hierarchical_checkpoints"

CHECKPOINT_VERSION = 1


def create_signature(dataset_path, feature_columns,
                     configurations, seasons):

    payload = {
        "architecture": "hierarchical_binary",
        "version": CHECKPOINT_VERSION,
        "configurations": configurations,
    }

    return create_base_signature(
        dataset_path,
        feature_columns,
        payload,
        seasons,
    )


def get_checkpoint_path(candidate, season):

    return CHECKPOINT_DIR / f"{candidate}_{season}.json"


def load_checkpoint(candidate, season, signature):

    path = get_checkpoint_path(candidate, season)

    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    if checkpoint["signature"] != signature:
        raise ValueError(
            f"Checkpoint incompativel: {path.name}"
        )

    return checkpoint


def save_checkpoint(candidate, season, signature,
                    metrics, predictions):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = get_checkpoint_path(candidate, season)

    temporary_path = path.with_suffix(".tmp")

    payload = {
        "signature": signature,
        "metrics": metrics,
        "predictions": predictions,
    }

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            allow_nan=False,
        )

    temporary_path.replace(path)

    return path