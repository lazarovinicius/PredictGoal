import argparse
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from backend.ml.config import (
    CLASS_ORDER,
    REPORTS_DIR,
    EXPECTED_FEATURES,
)

from backend.ml.preprocessing import (
    create_model_pipeline,
)

from backend.ml.feature_selection_experiment import (
    OPTIMIZED_PARAMS,
)

from backend.ml.temporal_validation import (
    prepare_temporal_folds,
)

from backend.ml.metrics import (
    calculate_metrics,
    validate_probabilities,
    print_metrics,
)


PROBABILITY_COLUMNS = [
    "prob_away",
    "prob_draw",
    "prob_home",
]

EXPECTED_OOF_MATCHES = 1520

EXPECTED_SEASONS = {
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
}


def create_oof_model():

    classifier = RandomForestClassifier(
        **OPTIMIZED_PARAMS
    )

    return create_model_pipeline(
        classifier,
        scale=False,
    )


def generate_fold_predictions(
    fold,
    scenario,
):

    X_train = fold["X_train"]
    y_train = fold["y_train"]

    X_validation = fold["X_validation"]
    y_validation = fold["y_validation"]

    train_metadata = fold["train_metadata"]
    validation_metadata = (
        fold["validation_metadata"]
    )

    if X_train.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            "Quantidade incorreta de features."
        )

    train_end = pd.to_datetime(
        train_metadata["date"]
    ).max()

    validation_start = pd.to_datetime(
        validation_metadata["date"]
    ).min()

    if train_end >= validation_start:
        raise ValueError(
            "Vazamento temporal identificado."
        )

    model = create_oof_model()

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    training_seconds = (
        time.perf_counter() - start
    )

    classes = list(model.classes_)

    if set(classes) != set(CLASS_ORDER):
        raise ValueError(
            "Classes inconsistentes."
        )

    indexes = [
        classes.index(label)
        for label in CLASS_ORDER
    ]

    probabilities = model.predict_proba(
        X_validation
    )[:, indexes]

    probabilities = validate_probabilities(
        probabilities
    )

    predictions = model.predict(
        X_validation
    )

    result = (
        validation_metadata
        .copy()
        .reset_index(drop=True)
    )

    result["scenario"] = scenario

    result["fold"] = fold["fold"]

    result["target"] = np.asarray(
        y_validation,
        dtype=int,
    )

    result["prediction"] = np.asarray(
        predictions,
        dtype=int,
    )

    result["train_end_date"] = train_end

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):
        result[column] = probabilities[
            :, index
        ]

    metrics = calculate_metrics(
        y_validation,
        predictions,
        probabilities,
    )

    return (
        result,
        metrics,
        training_seconds,
    )


def validate_oof_dataset(dataset):

    if len(dataset) != EXPECTED_OOF_MATCHES:
        raise ValueError(
            "Quantidade incorreta de partidas."
        )

    if dataset["match_id"].duplicated().any():
        raise ValueError(
            "Partidas OOF duplicadas."
        )

    if dataset.isna().any().any():
        raise ValueError(
            "Valores ausentes no dataset OOF."
        )

    seasons = set(dataset["season"])

    if seasons != EXPECTED_SEASONS:
        raise ValueError(
            "Temporadas OOF inconsistentes."
        )

    counts = dataset.groupby(
        "season"
    ).size()

    if not (counts == 380).all():
        raise ValueError(
            "Quantidade incorreta por temporada."
        )

    if dataset["fold"].nunique() != 4:
        raise ValueError(
            "Quantidade incorreta de folds."
        )

    if dataset["scenario"].nunique() != 1:
        raise ValueError(
            "Cenarios misturados."
        )

    dates = pd.to_datetime(
        dataset["date"]
    )

    train_end_dates = pd.to_datetime(
        dataset["train_end_date"]
    )

    if not (train_end_dates < dates).all():
        raise ValueError(
            "Vazamento temporal no dataset OOF."
        )

    if not dates.is_monotonic_increasing:
        raise ValueError(
            "Dataset fora da ordem cronologica."
        )

    probabilities = validate_probabilities(
        dataset[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)
    )

    targets = dataset[
        "target"
    ].to_numpy(dtype=int)

    predictions = dataset[
        "prediction"
    ].to_numpy(dtype=int)

    if not np.isin(
        targets,
        CLASS_ORDER,
    ).all():
        raise ValueError(
            "Targets invalidos."
        )

    expected_predictions = np.asarray(
        CLASS_ORDER
    )[probabilities.argmax(axis=1)]

    if not np.array_equal(
        predictions,
        expected_predictions,
    ):
        raise ValueError(
            "Previsoes inconsistentes."
        )

    return True


def generate_oof_predictions(
    use_warmup=False,
):

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    folds = prepare_temporal_folds(
        use_warmup=use_warmup
    )

    print("=" * 65)

    print(
        "PREDICTGOAL - PREVISOES OOF"
    )

    print("=" * 65)

    print("\nCenario:", scenario)

    print("Folds:", len(folds))

    print(
        "Features:",
        EXPECTED_FEATURES,
    )

    print("Teste final reservado: Sim")

    frames = []

    start = time.perf_counter()

    for fold in folds:

        result, metrics, elapsed = (
            generate_fold_predictions(
                fold,
                scenario,
            )
        )

        frames.append(result)

        season = result[
            "season"
        ].iloc[0]

        print("\n" + "-" * 65)

        print("Fold:", fold["fold"])

        print("Temporada:", season)

        print(
            "Partidas de treino:",
            len(fold["X_train"]),
        )

        print(
            "Previsoes geradas:",
            len(result),
        )

        print(
            "Acuracia:",
            f"{metrics['accuracy']:.2%}",
        )

        print(
            "Log Loss:",
            f"{metrics['log_loss']:.6f}",
        )

        print(
            "Tempo de treino:",
            f"{elapsed:.2f}s",
        )

    dataset = pd.concat(
        frames,
        ignore_index=True,
    )

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    validate_oof_dataset(dataset)

    probabilities = dataset[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    metrics = calculate_metrics(
        dataset["target"],
        dataset["prediction"],
        probabilities,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        REPORTS_DIR
        / f"oof_predictions_{scenario}.csv"
    )

    dataset.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 65)

    print("RESULTADOS OOF CONSOLIDADOS")

    print("=" * 65)

    print_metrics(metrics)

    print(
        "\nTotal de previsoes:",
        len(dataset),
    )

    print(
        "Partidas duplicadas:",
        dataset["match_id"]
        .duplicated().sum(),
    )

    print(
        "Valores ausentes:",
        dataset.isna().sum().sum(),
    )

    print(
        "Soma das probabilidades valida:",
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
        ),
    )

    print(
        "Empates reais:",
        int(
            (dataset["target"] == 1).sum()
        ),
    )

    print(
        "Empates previstos:",
        int(
            (dataset["prediction"] == 1).sum()
        ),
    )

    print(
        "Probabilidade media de empate:",
        f"{dataset['prob_draw'].mean():.2%}",
    )

    print(
        "\nArquivo gerado:",
        output_path,
    )

    print(
        "Tamanho:",
        output_path.stat().st_size,
        "bytes",
    )

    print(
        "Tempo total:",
        f"{time.perf_counter() - start:.2f}s",
    )

    print(
        "Validacao externa utilizada: Nao"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "\nPrevisoes OOF geradas com sucesso!"
    )

    return dataset


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Geracao de previsoes OOF"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    args = parser.parse_args()

    generate_oof_predictions(
        use_warmup=args.warmup
    )


if __name__ == "__main__":
    main()
