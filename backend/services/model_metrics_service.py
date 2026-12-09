from datetime import datetime

from backend.explainability.model_loader import (
    load_model,
)

from backend.explainability.operational_model_loader import (
    load_operational_model,
)


def metricas_modelo():

    scientific = load_model()

    operational = load_operational_model()

    metrics = scientific["test_metrics"]

    updated_at = datetime.fromisoformat(
        operational["trained_at_utc"]
    )

    return {

        "modelo": "Random Forest",

        "acuracia": float(
            metrics["accuracy"]
        ),

        "log_loss": float(
            metrics["log_loss"]
        ),

        "brier_score": float(
            metrics["brier_score"]
        ),

        "partidas_treino": scientific[
            "train_matches"
        ],

        "partidas_teste": 760,

        "atualizado_em": updated_at,

        "data_avaliacao_cientifica": None,

        "data_treinamento_operacional": updated_at,

        "referencia_atualizado_em": (
            "treinamento_operacional"
        ),

        "modelo_avaliado": "scientific",

        "versao": scientific[
            "model_version"
        ],

        "partidas_treino_operacional": operational[
            "train_matches"
        ],

        "operacional_avaliado": False,

        "observacao": (
            "As metricas pertencem ao modelo "
            "cientifico. O modelo operacional "
            "ainda nao possui avaliacao "
            "preditiva independente."
        ),
    }