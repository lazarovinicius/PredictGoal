
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


CORRELATION_THRESHOLDS = (
    None,
    0.99,
    0.95,
    0.90,
    0.85,
    0.80,
)


class CorrelationFeatureSelector(
    BaseEstimator,
    TransformerMixin
):
    """
    Seleciona caracteristicas com base na correlacao
    absoluta de Pearson.

    A selecao e ajustada exclusivamente nos dados
    fornecidos ao metodo fit.
    """

    def __init__(self, threshold=None):
        self.threshold = threshold

    def _validate_threshold(self):
        if self.threshold is None:
            return

        if not isinstance(
            self.threshold,
            (int, float)
        ):
            raise ValueError(
                "O limite deve ser numerico ou None."
            )

        if not 0 < self.threshold <= 1:
            raise ValueError(
                "O limite deve estar entre 0 e 1."
            )

    def _validate_dataframe(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "A entrada deve ser um DataFrame."
            )

        if X.empty:
            raise ValueError(
                "O DataFrame nao pode estar vazio."
            )

        if X.columns.duplicated().any():
            raise ValueError(
                "Existem colunas duplicadas."
            )

        non_numeric = X.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        if non_numeric:
            raise ValueError(
                f"Colunas nao numericas: {non_numeric}"
            )

        if np.isinf(
            X.to_numpy(dtype=float)
        ).any():
            raise ValueError(
                "Existem valores infinitos."
            )

    def fit(self, X, y=None):
        self._validate_threshold()
        self._validate_dataframe(X)

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]

        self.selected_features_ = []
        self.removed_features_ = []
        self.removal_details_ = []

        if self.threshold is None:
            self.selected_features_ = (
                X.columns.tolist()
            )

            return self

        correlation = X.corr().abs()

        for feature in X.columns:
            correlated_features = []

            for selected in self.selected_features_:
                value = correlation.loc[
                    selected,
                    feature
                ]

                if (
                    pd.notna(value)
                    and value >= self.threshold
                ):
                    correlated_features.append(
                        (selected, float(value))
                    )

            if correlated_features:
                reference, value = max(
                    correlated_features,
                    key=lambda item: item[1]
                )

                self.removed_features_.append(
                    feature
                )

                self.removal_details_.append({
                    "removed_feature": feature,
                    "reference_feature": reference,
                    "correlation": value,
                })

            else:
                self.selected_features_.append(
                    feature
                )

        if not self.selected_features_:
            raise ValueError(
                "Nenhuma caracteristica selecionada."
            )

        return self

    def transform(self, X):
        check_is_fitted(
            self,
            "selected_features_"
        )

        self._validate_dataframe(X)

        missing_columns = [
            feature
            for feature in self.feature_names_in_
            if feature not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                "Caracteristicas ausentes: "
                f"{missing_columns}"
            )

        return X.loc[
            :,
            self.selected_features_
        ].copy()

    def get_feature_names_out(
        self,
        input_features=None
    ):
        check_is_fitted(
            self,
            "selected_features_"
        )

        if input_features is not None:
            if list(input_features) != list(
                self.feature_names_in_
            ):
                raise ValueError(
                    "Caracteristicas de entrada "
                    "inconsistentes."
                )

        return np.asarray(
            self.selected_features_,
            dtype=object
        )

    def get_selection_report(self):
        check_is_fitted(
            self,
            "selected_features_"
        )

        original = self.n_features_in_

        selected = len(
            self.selected_features_
        )

        removed = len(
            self.removed_features_
        )

        return {
            "threshold": self.threshold,
            "original_features": original,
            "selected_features": selected,
            "removed_features": removed,
            "reduction_percentage": (
                removed / original * 100
            ),
            "selected_feature_names": list(
                self.selected_features_
            ),
            "removed_feature_names": list(
                self.removed_features_
            ),
            "removal_details": list(
                self.removal_details_
            ),
        }


def create_selection_pipeline(
    model,
    threshold=None,
    scale=False
):
    from sklearn.pipeline import Pipeline

    from backend.ml.preprocessing import (
        create_preprocessor
    )

    return Pipeline([
        (
            "selector",
            CorrelationFeatureSelector(
                threshold=threshold
            )
        ),
        (
            "preprocessor",
            create_preprocessor(
                scale=scale
            )
        ),
        (
            "model",
            model
        ),
    ])


def main():
    from backend.ml.split_data import (
        prepare_ml_data
    )

    print("=" * 65)
    print("PREDICTGOAL - SELECAO DE CARACTERISTICAS")
    print("=" * 65)

    for use_warmup in (False, True):
        data = prepare_ml_data(
            use_warmup=use_warmup
        )

        X_train = data["X_train"]
        X_validation = data["X_validation"]

        scenario = (
            "warmup"
            if use_warmup
            else "normal"
        )

        print()
        print(f"Cenario: {scenario}")
        print("-" * 65)

        results = []

        for threshold in CORRELATION_THRESHOLDS:
            selector = CorrelationFeatureSelector(
                threshold=threshold
            )

            X_train_selected = (
                selector.fit_transform(X_train)
            )

            X_validation_selected = (
                selector.transform(X_validation)
            )

            report = (
                selector.get_selection_report()
            )

            if list(
                X_train_selected.columns
            ) != list(
                X_validation_selected.columns
            ):
                raise ValueError(
                    "Colunas inconsistentes."
                )

            if len(X_train_selected) != len(
                X_train
            ):
                raise ValueError(
                    "Quantidade de linhas alterada."
                )

            if len(X_validation_selected) != len(
                X_validation
            ):
                raise ValueError(
                    "Validacao alterada."
                )

            results.append({
                "threshold": (
                    "complete"
                    if threshold is None
                    else str(threshold)
                ),
                "original": report[
                    "original_features"
                ],
                "selected": report[
                    "selected_features"
                ],
                "removed": report[
                    "removed_features"
                ],
                "reduction_pct": report[
                    "reduction_percentage"
                ],
            })

        summary = pd.DataFrame(results)

        print(
            summary.round(2).to_string(
                index=False
            )
        )

    print()
    print("Teste final utilizado: Nao")
    print("Modelos treinados: Nenhum")
    print()
    print(
        "Selecao de caracteristicas "
        "validada com sucesso!"
    )


if __name__ == "__main__":
    main()
