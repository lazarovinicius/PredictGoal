import argparse

import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from backend.ml.config import (
    IMPUTATION_STRATEGY,
    ADD_MISSING_INDICATORS,
)

from backend.ml.split_data import prepare_ml_data


# ==========================================================
# CRIACAO DO PRE-PROCESSADOR
# ==========================================================

def create_preprocessor(scale=False):

    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy=IMPUTATION_STRATEGY,
                add_indicator=ADD_MISSING_INDICATORS,
                keep_empty_features=True,
            ),
        ),
    ]

    if scale:
        steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    return Pipeline(steps)


# ==========================================================
# CRIACAO DO PIPELINE COMPLETO DO MODELO
# ==========================================================

def create_model_pipeline(model, scale=False):

    return Pipeline(
        [
            (
                "preprocessor",
                create_preprocessor(scale=scale),
            ),
            (
                "model",
                model,
            ),
        ]
    )


# ==========================================================
# VALIDACAO DAS MATRIZES TRANSFORMADAS
# ==========================================================

def validate_transformed_data(
    X_original,
    X_transformed,
    name,
):

    if len(X_original) != len(X_transformed):
        raise ValueError(
            f"Quantidade de partidas alterada em {name}."
        )

    if np.isnan(X_transformed).any():
        raise ValueError(
            f"Valores ausentes encontrados em {name}."
        )

    if not np.isfinite(X_transformed).all():
        raise ValueError(
            f"Valores invalidos encontrados em {name}."
        )


# ==========================================================
# TESTE DO PRE-PROCESSAMENTO
# ==========================================================

def test_preprocessing(
    use_warmup=False,
    scale=False,
):

    data = prepare_ml_data(
        use_warmup=use_warmup
    )

    X_train = data["X_train"]
    X_validation = data["X_validation"]

    if X_train.isna().all().any():
        raise ValueError(
            "Existem caracteristicas totalmente "
            "ausentes no treinamento."
        )

    preprocessor = create_preprocessor(
        scale=scale
    )

    # Ajuste exclusivamente com dados de treinamento.

    X_train_transformed = (
        preprocessor.fit_transform(X_train)
    )

    # Validacao utiliza o pre-processador ja ajustado.

    X_validation_transformed = (
        preprocessor.transform(X_validation)
    )

    validate_transformed_data(
        X_train,
        X_train_transformed,
        "treinamento",
    )

    validate_transformed_data(
        X_validation,
        X_validation_transformed,
        "validacao",
    )

    if (
        X_train_transformed.shape[1]
        != X_validation_transformed.shape[1]
    ):
        raise ValueError(
            "Dimensoes inconsistentes."
        )

    imputer = preprocessor.named_steps[
        "imputer"
    ]

    feature_names = (
        preprocessor.get_feature_names_out(
            data["feature_columns"]
        )
    )

    if len(feature_names) != X_train_transformed.shape[1]:
        raise ValueError(
            "Nomes das caracteristicas inconsistentes."
        )

    indicator_count = (
        len(imputer.indicator_.features_)
        if imputer.indicator_ is not None
        else 0
    )

    expected_medians = (
        X_train.median().to_numpy(dtype=float)
    )

    medians_correct = np.allclose(
        imputer.statistics_,
        expected_medians,
    )

    if not medians_correct:
        raise ValueError(
            "Medianas diferentes das medianas de treino."
        )

    print("=" * 65)
    print("PREDICTGOAL - PRE-PROCESSAMENTO")
    print("=" * 65)

    print(
        "\nAquecimento:",
        "ATIVADO" if use_warmup else "DESATIVADO",
    )

    print(
        "Padronizacao:",
        "ATIVADA" if scale else "DESATIVADA",
    )

    print(
        "Estrategia:",
        IMPUTATION_STRATEGY,
    )

    print(
        "Caracteristicas originais:",
        X_train.shape[1],
    )

    print(
        "Indicadores de ausencia:",
        indicator_count,
    )

    print(
        "Caracteristicas transformadas:",
        X_train_transformed.shape[1],
    )

    print("\nTREINAMENTO")
    print("-" * 50)

    print(
        "Dimensoes originais:",
        X_train.shape,
    )

    print(
        "Dimensoes transformadas:",
        X_train_transformed.shape,
    )

    print(
        "Valores ausentes antes:",
        X_train.isna().sum().sum(),
    )

    print(
        "Valores ausentes depois:",
        np.isnan(X_train_transformed).sum(),
    )

    print("\nVALIDACAO")
    print("-" * 50)

    print(
        "Dimensoes originais:",
        X_validation.shape,
    )

    print(
        "Dimensoes transformadas:",
        X_validation_transformed.shape,
    )

    print(
        "Valores ausentes antes:",
        X_validation.isna().sum().sum(),
    )

    print(
        "Valores ausentes depois:",
        np.isnan(X_validation_transformed).sum(),
    )

    print("\nPROTECAO TEMPORAL")
    print("-" * 50)

    print(
        "Medianas calculadas somente no treino:",
        medians_correct,
    )

    print(
        "Teste final utilizado no ajuste: Nao"
    )

    if scale:

        max_mean = float(
            np.abs(
                X_train_transformed.mean(axis=0)
            ).max()
        )

        print(
            "\nMaior media absoluta apos padronizacao:",
            round(max_mean, 10),
        )

        if max_mean > 1e-8:
            raise ValueError(
                "Falha na padronizacao."
            )

    print("\n" + "=" * 65)

    print("Valores infinitos: 0")
    print("Valores ausentes apos transformacao: 0")
    print("Pre-processamento aprovado!")

    return preprocessor


# ==========================================================
# EXECUCAO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Pre-processamento do PredictGoal"
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    parser.add_argument(
        "--scale",
        action="store_true",
    )

    args = parser.parse_args()

    test_preprocessing(
        use_warmup=args.warmup,
        scale=args.scale,
    )


if __name__ == "__main__":
    main()
