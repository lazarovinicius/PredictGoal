import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
    classification_report,
)

from backend.ml.config import (
    CLASS_ORDER,
    CLASS_NAMES_PT,
)


def validate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if probabilities.ndim != 2:
        raise ValueError(
            "Matriz de probabilidades invalida."
        )

    if probabilities.shape[1] != len(CLASS_ORDER):
        raise ValueError(
            "Quantidade incorreta de classes."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilidades invalidas."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Probabilidades fora do intervalo."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
    ):
        raise ValueError(
            "As probabilidades devem somar 1."
        )

    return probabilities


def calculate_brier_score(
    y_true,
    probabilities,
):

    probabilities = validate_probabilities(
        probabilities
    )

    y_true = np.asarray(y_true)

    encoded = np.column_stack(
        [
            (y_true == label).astype(float)
            for label in CLASS_ORDER
        ]
    )

    return float(
        np.mean(
            np.sum(
                (probabilities - encoded) ** 2,
                axis=1,
            )
        )
    )


def calculate_metrics(
    y_true,
    y_pred,
    probabilities,
):

    probabilities = validate_probabilities(
        probabilities
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if not (
        len(y_true)
        == len(y_pred)
        == len(probabilities)
    ):
        raise ValueError(
            "Quantidade de previsoes inconsistente."
        )

    if not np.isin(y_true, CLASS_ORDER).all():
        raise ValueError(
            "Classes reais invalidas."
        )

    if not np.isin(y_pred, CLASS_ORDER).all():
        raise ValueError(
            "Classes previstas invalidas."
        )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )
        ),

        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )
        ),

        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=CLASS_ORDER,
            )
        ),

        "brier_score": calculate_brier_score(
            y_true,
            probabilities,
        ),
    }


def evaluate_model(model, X, y):

    classes = list(model.classes_)

    if set(classes) != set(CLASS_ORDER):
        raise ValueError(
            "Classes do modelo inconsistentes."
        )

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    # Garante a ordem:
    # 0 = visitante
    # 1 = empate
    # 2 = mandante

    indexes = [
        classes.index(label)
        for label in CLASS_ORDER
    ]

    probabilities = probabilities[:, indexes]

    metrics = calculate_metrics(
        y,
        predictions,
        probabilities,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=CLASS_ORDER,
    )

    report = classification_report(
        y,
        predictions,
        labels=CLASS_ORDER,
        target_names=[
            CLASS_NAMES_PT[label]
            for label in CLASS_ORDER
        ],
        zero_division=0,
        output_dict=True,
    )

    return {
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def print_metrics(metrics):

    percentage_metrics = {
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    }

    for name, value in metrics.items():

        if name in percentage_metrics:

            print(
                f"{name:22s}: {value * 100:.2f}%"
            )

        else:

            print(
                f"{name:22s}: {value:.6f}"
            )


def print_confusion_matrix(matrix):

    print("\nMATRIZ DE CONFUSAO")
    print("Linhas: resultados reais")
    print("Colunas: resultados previstos")
    print()

    print("              VIS   EMP   MAN")

    labels = [
        "Visitante",
        "Empate",
        "Mandante",
    ]

    for label, row in zip(labels, matrix):

        print(
            f"{label:12s}"
            + "".join(
                f"{value:6d}"
                for value in row
            )
        )
