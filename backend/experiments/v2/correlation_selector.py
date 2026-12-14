import numpy as np
import pandas as pd


CORRELATION_THRESHOLDS = (
    None,
    0.99,
    0.95,
    0.90,
    0.85,
    0.80,
)


def select_features_by_correlation(
    X_train,
    threshold=None,
):

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train deve ser um DataFrame.")

    if X_train.empty:
        raise ValueError("Dataset vazio.")

    if X_train.columns.duplicated().any():
        raise ValueError("Features duplicadas.")

    if threshold is None:
        return list(X_train.columns), []

    if not 0 < threshold <= 1:
        raise ValueError("Limite de correlacao invalido.")

    correlation = X_train.corr(
        method="pearson",
        min_periods=30,
    ).abs()

    selected = []
    removed = []

    for column in X_train.columns:

        redundant = False

        for previous in selected:

            value = correlation.loc[
                previous, column
            ]

            if np.isfinite(value) and value >= threshold:

                redundant = True
                break

        if redundant:
            removed.append(column)
        else:
            selected.append(column)

    if not selected:
        raise ValueError("Nenhuma feature selecionada.")

    if len(selected) + len(removed) != X_train.shape[1]:
        raise ValueError("Contagem de features incorreta.")

    return selected, removed