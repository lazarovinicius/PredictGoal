import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    log_loss,
    confusion_matrix,
)


def evaluate_predictions(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(
        probabilities, dtype=float
    )

    if probabilities.shape != (len(y_true), 3):
        raise ValueError("Formato de probabilidades invalido.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilidades nao finitas.")

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilidades fora do intervalo.")

    if not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-6
    ):
        raise ValueError("Probabilidades nao somam 1.")

    predictions = probabilities.argmax(axis=1)

    encoded = np.eye(3)[y_true]

    brier = np.mean(
        np.sum(
            (probabilities - encoded) ** 2,
            axis=1,
        )
    )

    recalls = recall_score(
        y_true,
        predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1, 2],
            )
        ),
        "brier_score": float(brier),
        "away_recall": float(recalls[0]),
        "draw_recall": float(recalls[1]),
        "home_recall": float(recalls[2]),
        "correct_predictions": int(
            (predictions == y_true).sum()
        ),
        "predicted_draws": int(
            (predictions == 1).sum()
        ),
        "actual_draws": int(
            (y_true == 1).sum()
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1, 2],
        ).tolist(),
    }