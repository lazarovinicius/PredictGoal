import argparse

import numpy as np
import pandas as pd

from backend.ml.config import (
    TRAIN_SEASONS,
    VALIDATION_SEASONS,
    TEST_SEASONS,
    WARMUP_SEASON,
    CLASS_ORDER,
)

from backend.ml.split_data import (
    load_dataset,
    get_feature_columns,
)


MIN_TRAIN_SEASONS = 3


# ==========================================================
# CRIACAO DOS FOLDS TEMPORAIS
# ==========================================================

def create_temporal_folds(
    dataset,
    use_warmup=False,
):

    feature_columns = get_feature_columns(
        dataset
    )

    seasons = list(TRAIN_SEASONS)

    folds = []

    for index in range(
        MIN_TRAIN_SEASONS,
        len(seasons),
    ):

        train_seasons = seasons[:index]

        validation_season = seasons[index]

        if use_warmup:

            train_seasons = [
                season
                for season in train_seasons
                if season != WARMUP_SEASON
            ]

        train = dataset.loc[
            dataset["season"].isin(
                train_seasons
            )
        ].copy()

        validation = dataset.loc[
            dataset["season"]
            == validation_season
        ].copy()

        train = train.sort_values(
            ["date", "match_id"]
        )

        validation = validation.sort_values(
            ["date", "match_id"]
        )

        fold = {
            "fold": len(folds) + 1,

            "train_seasons": tuple(
                train_seasons
            ),

            "validation_season": (
                validation_season
            ),

            "X_train": train[
                feature_columns
            ].copy(),

            "y_train": train[
                "target"
            ].copy(),

            "X_validation": validation[
                feature_columns
            ].copy(),

            "y_validation": validation[
                "target"
            ].copy(),

            "train_metadata": train[
                ["match_id", "season", "date"]
            ].copy(),

            "validation_metadata": validation[
                ["match_id", "season", "date"]
            ].copy(),

            "feature_columns": (
                feature_columns.copy()
            ),

            "use_warmup": use_warmup,
        }

        validate_fold(fold)

        folds.append(fold)

    if len(folds) != 4:

        raise ValueError(
            "Quantidade inesperada de folds."
        )

    return folds


# ==========================================================
# VALIDACAO INDIVIDUAL
# ==========================================================

def validate_fold(fold):

    train = fold["train_metadata"]

    validation = fold[
        "validation_metadata"
    ]

    if train.empty or validation.empty:

        raise ValueError(
            "Fold possui conjunto vazio."
        )

    if (
        train["date"].max()
        >= validation["date"].min()
    ):

        raise ValueError(
            "Vazamento temporal detectado."
        )

    train_ids = set(
        train["match_id"]
    )

    validation_ids = set(
        validation["match_id"]
    )

    if train_ids & validation_ids:

        raise ValueError(
            "Partidas sobrepostas no fold."
        )

    used_seasons = (
        set(train["season"])
        | set(validation["season"])
    )

    reserved_seasons = (
        set(VALIDATION_SEASONS)
        | set(TEST_SEASONS)
    )

    if used_seasons & reserved_seasons:

        raise ValueError(
            "Temporada reservada utilizada."
        )

    if not used_seasons.issubset(
        set(TRAIN_SEASONS)
    ):

        raise ValueError(
            "Temporada nao autorizada."
        )

    if fold["use_warmup"]:

        if WARMUP_SEASON in used_seasons:

            raise ValueError(
                "Temporada de aquecimento utilizada."
            )

    if len(validation) != 380:

        raise ValueError(
            "Validacao deve possuir 380 partidas."
        )

    expected_train_matches = (
        len(fold["train_seasons"]) * 380
    )

    if len(train) != expected_train_matches:

        raise ValueError(
            "Quantidade incorreta de treino."
        )

    X_train = fold["X_train"]

    X_validation = fold["X_validation"]

    if not X_train.columns.equals(
        X_validation.columns
    ):

        raise ValueError(
            "Caracteristicas inconsistentes."
        )

    if X_train.shape[1] != 245:

        raise ValueError(
            "Quantidade incorreta de caracteristicas."
        )

    if "target" in X_train.columns:

        raise ValueError(
            "Target presente nas caracteristicas."
        )

    for key in (
        "y_train",
        "y_validation",
    ):

        if set(fold[key].unique()) != set(
            CLASS_ORDER
        ):

            raise ValueError(
                "Classes ausentes no fold."
            )

    return True


# ==========================================================
# VALIDACAO DA SEQUENCIA DOS FOLDS
# ==========================================================

def validate_fold_sequence(folds):

    all_validation_ids = set()

    previous_train_ids = set()

    previous_validation_ids = set()

    for fold in folds:

        validate_fold(fold)

        train_ids = set(
            fold["train_metadata"]["match_id"]
        )

        validation_ids = set(
            fold["validation_metadata"]["match_id"]
        )

        if not previous_train_ids.issubset(
            train_ids
        ):

            raise ValueError(
                "Janela de treino nao expansiva."
            )

        if not previous_validation_ids.issubset(
            train_ids
        ):

            raise ValueError(
                "Validacao anterior ausente "
                "no treino seguinte."
            )

        if all_validation_ids & validation_ids:

            raise ValueError(
                "Validacoes sobrepostas."
            )

        all_validation_ids.update(
            validation_ids
        )

        previous_train_ids = train_ids

        previous_validation_ids = (
            validation_ids
        )

    return True


# ==========================================================
# PREPARACAO
# ==========================================================

def prepare_temporal_folds(
    use_warmup=False,
):

    dataset = load_dataset()

    folds = create_temporal_folds(
        dataset,
        use_warmup=use_warmup,
    )

    validate_fold_sequence(folds)

    return folds


# ==========================================================
# RELATORIO
# ==========================================================

def print_fold_summary(folds):

    rows = []

    for fold in folds:

        train = fold["train_metadata"]

        validation = fold[
            "validation_metadata"
        ]

        print("\n" + "-" * 65)

        print("FOLD:", fold["fold"])

        print(
            "Temporadas de treino:",
            ", ".join(
                fold["train_seasons"]
            ),
        )

        print(
            "Temporada de validacao:",
            fold["validation_season"],
        )

        print(
            "Periodo de treino:",
            train["date"].min().date(),
            "ate",
            train["date"].max().date(),
        )

        print(
            "Periodo de validacao:",
            validation["date"].min().date(),
            "ate",
            validation["date"].max().date(),
        )

        print(
            "X_train:",
            fold["X_train"].shape,
        )

        print(
            "X_validation:",
            fold["X_validation"].shape,
        )

        print(
            "Valores ausentes no treino:",
            fold["X_train"].isna().sum().sum(),
        )

        print(
            "Ordem cronologica: APROVADA"
        )

        print(
            "Sobreposicao: Nenhuma"
        )

        rows.append(
            {
                "fold": fold["fold"],
                "train_matches": len(train),
                "validation_matches": len(validation),
                "validation_season": (
                    fold["validation_season"]
                ),
            }
        )

    summary = pd.DataFrame(rows)

    print("\n" + "=" * 65)

    print("RESUMO DOS FOLDS")

    print("=" * 65)

    print(
        summary.to_string(index=False)
    )

    print(
        "\nTotal de folds:",
        len(folds),
    )

    print(
        "Total de partidas distintas de validacao:",
        summary["validation_matches"].sum(),
    )

    print(
        "Media de partidas de treino:",
        np.mean(summary["train_matches"]),
    )

    print(
        "Validacao externa 2023-24 utilizada: Nao"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "\nValidacao temporal preparada com sucesso!"
    )


# ==========================================================
# EXECUCAO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validacao temporal do PredictGoal"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 65)

    print("PREDICTGOAL - VALIDACAO TEMPORAL")

    print("=" * 65)

    print(
        "\nAquecimento:",
        "ATIVADO"
        if args.warmup
        else "DESATIVADO",
    )

    folds = prepare_temporal_folds(
        use_warmup=args.warmup
    )

    print_fold_summary(folds)


if __name__ == "__main__":
    main()
