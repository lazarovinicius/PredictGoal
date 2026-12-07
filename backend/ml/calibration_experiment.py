import argparse
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from backend.ml.config import (
    CLASS_ORDER,
    REPORTS_DIR,
)

from backend.ml.metrics import (
    calculate_metrics,
    validate_probabilities,
)

from backend.ml.oof_predictions import (
    PROBABILITY_COLUMNS,
    validate_oof_dataset,
)

from backend.ml.calibration import (
    ProbabilityCalibrator,
    CALIBRATION_METHODS,
    calculate_calibration_metrics,
)


N_BINS = 10

EVALUATION_SEASONS = (
    "2021-22",
    "2022-23",
)

EXPECTED_EVALUATION_MATCHES = 760


# ==========================================================
# CARREGAMENTO DAS PREVISOES OOF
# ==========================================================

def load_oof_predictions(use_warmup=False):

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    path = (
        REPORTS_DIR
        / f"oof_predictions_{scenario}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Arquivo nao encontrado: {path}"
        )

    dataset = pd.read_csv(path)

    dataset["date"] = pd.to_datetime(
        dataset["date"]
    )

    dataset["train_end_date"] = pd.to_datetime(
        dataset["train_end_date"]
    )

    dataset = dataset.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    validate_oof_dataset(dataset)

    if set(dataset["scenario"]) != {scenario}:

        raise ValueError(
            "Cenario OOF inconsistente."
        )

    return dataset


# ==========================================================
# DIVISAO TEMPORAL DA CALIBRACAO
# ==========================================================

def create_calibration_folds(dataset):

    folds = []

    for index, season in enumerate(
        EVALUATION_SEASONS,
        start=1,
    ):

        evaluation = dataset[
            dataset["season"] == season
        ].copy()

        if len(evaluation) != 380:

            raise ValueError(
                "Quantidade incorreta de partidas."
            )

        evaluation_start = (
            evaluation["date"].min()
        )

        calibration = dataset[
            dataset["date"] < evaluation_start
        ].copy()

        expected_calibration = (
            760 if index == 1 else 1140
        )

        if len(calibration) != expected_calibration:

            raise ValueError(
                "Quantidade incorreta de "
                "amostras de calibracao."
            )

        if (
            calibration["date"].max()
            >= evaluation["date"].min()
        ):

            raise ValueError(
                "Vazamento temporal detectado."
            )

        calibration_ids = set(
            calibration["match_id"]
        )

        evaluation_ids = set(
            evaluation["match_id"]
        )

        if calibration_ids & evaluation_ids:

            raise ValueError(
                "Partidas compartilhadas entre "
                "calibracao e avaliacao."
            )

        if set(calibration["target"]) != set(CLASS_ORDER):

            raise ValueError(
                "Classes ausentes na calibracao."
            )

        if set(evaluation["target"]) != set(CLASS_ORDER):

            raise ValueError(
                "Classes ausentes na avaliacao."
            )

        folds.append({
            "fold": index,
            "evaluation_season": season,
            "calibration": calibration,
            "evaluation": evaluation,
        })

    if len(folds) != 2:

        raise ValueError(
            "Quantidade incorreta de folds."
        )

    all_evaluation_ids = pd.concat([
        fold["evaluation"]["match_id"]
        for fold in folds
    ])

    if (
        len(all_evaluation_ids)
        != EXPECTED_EVALUATION_MATCHES
        or all_evaluation_ids.duplicated().any()
    ):

        raise ValueError(
            "Partidas de avaliacao inconsistentes."
        )

    return folds


# ==========================================================
# AVALIACAO DAS PROBABILIDADES
# ==========================================================

def evaluate_probabilities(
    y_true,
    probabilities,
):

    probabilities = validate_probabilities(
        probabilities
    )

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    predictions = np.asarray(
        CLASS_ORDER
    )[probabilities.argmax(axis=1)]

    metrics = calculate_metrics(
        y_true,
        predictions,
        probabilities,
    )

    calibration_metrics = (
        calculate_calibration_metrics(
            y_true,
            probabilities,
            n_bins=N_BINS,
        )
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=CLASS_ORDER,
    )

    draw_actual = int(
        (y_true == 1).sum()
    )

    draw_predicted = int(
        (predictions == 1).sum()
    )

    draw_correct = int(
        (
            (y_true == 1)
            & (predictions == 1)
        ).sum()
    )

    draw_recall = (
        draw_correct / draw_actual
        if draw_actual > 0
        else 0.0
    )

    draw_precision = (
        draw_correct / draw_predicted
        if draw_predicted > 0
        else 0.0
    )

    result = {
        **metrics,

        "macro_ece": (
            calibration_metrics["macro_ece"]
        ),

        "macro_mce": (
            calibration_metrics["macro_mce"]
        ),

        "top_label_ece": (
            calibration_metrics["top_label_ece"]
        ),

        "top_label_mce": (
            calibration_metrics["top_label_mce"]
        ),

        "away_ece": (
            calibration_metrics["per_class"]
            ["away"]["ece"]
        ),

        "draw_ece": (
            calibration_metrics["per_class"]
            ["draw"]["ece"]
        ),

        "home_ece": (
            calibration_metrics["per_class"]
            ["home"]["ece"]
        ),

        "draw_actual": draw_actual,

        "draw_predicted": draw_predicted,

        "draw_correct": draw_correct,

        "draw_recall": float(draw_recall),

        "draw_precision": float(draw_precision),

        "mean_draw_probability": float(
            probabilities[:, 1].mean()
        ),

        "actual_draw_rate": float(
            (y_true == 1).mean()
        ),
    }

    return (
        result,
        calibration_metrics,
        matrix.tolist(),
        predictions,
    )


# ==========================================================
# EXECUCAO DE UM FOLD
# ==========================================================

def evaluate_calibration_fold(
    fold,
    method,
    scenario,
):

    calibration = fold["calibration"]

    evaluation = fold["evaluation"]

    p_calibration = calibration[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    y_calibration = calibration[
        "target"
    ].to_numpy(dtype=int)

    p_evaluation = evaluation[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    y_evaluation = evaluation[
        "target"
    ].to_numpy(dtype=int)

    start = time.perf_counter()

    calibrator = ProbabilityCalibrator(
        method=method
    )

    calibrator.fit(
        p_calibration,
        y_calibration,
    )

    calibrated = calibrator.transform(
        p_evaluation
    )

    elapsed = time.perf_counter() - start

    validate_probabilities(calibrated)

    if method == "original":

        if not np.array_equal(
            calibrated,
            p_evaluation,
        ):

            raise ValueError(
                "Metodo original alterou probabilidades."
            )

    if method == "temperature":

        if not np.array_equal(
            calibrated.argmax(axis=1),
            p_evaluation.argmax(axis=1),
        ):

            raise ValueError(
                "Temperature Scaling alterou "
                "a classe mais provavel."
            )

    (
        metrics,
        calibration_details,
        matrix,
        predictions,
    ) = evaluate_probabilities(
        y_evaluation,
        calibrated,
    )

    row = {
        "scenario": scenario,

        "method": method,

        "fold": fold["fold"],

        "evaluation_season": (
            fold["evaluation_season"]
        ),

        "calibration_matches": len(calibration),

        "evaluation_matches": len(evaluation),

        "temperature": float(
            calibrator.temperature_
        ),

        **metrics,

        "elapsed_seconds": elapsed,
    }

    details = {
        **row,

        "calibration_start": str(
            calibration["date"].min().date()
        ),

        "calibration_end": str(
            calibration["date"].max().date()
        ),

        "evaluation_start": str(
            evaluation["date"].min().date()
        ),

        "evaluation_end": str(
            evaluation["date"].max().date()
        ),

        "confusion_matrix": matrix,

        "calibration_details": calibration_details,
    }

    prediction_frame = evaluation[
        ["match_id", "season", "date", "target"]
    ].copy()

    prediction_frame["scenario"] = scenario

    prediction_frame["method"] = method

    prediction_frame["fold"] = fold["fold"]

    prediction_frame["prediction"] = predictions

    for index, column in enumerate(
        PROBABILITY_COLUMNS
    ):

        prediction_frame[column] = (
            calibrated[:, index]
        )

        prediction_frame[
            f"original_{column}"
        ] = p_evaluation[:, index]

    return (
        row,
        details,
        prediction_frame,
    )


# ==========================================================
# CONSOLIDACAO DOS RESULTADOS
# ==========================================================

def summarize_calibration_results(
    fold_results,
    predictions,
):

    summaries = []

    for method in CALIBRATION_METHODS:

        rows = fold_results[
            fold_results["method"] == method
        ]

        data = predictions[
            predictions["method"] == method
        ]

        if len(rows) != 2:

            raise ValueError(
                "Quantidade incorreta de folds."
            )

        if len(data) != EXPECTED_EVALUATION_MATCHES:

            raise ValueError(
                "Quantidade incorreta de previsoes."
            )

        if data["match_id"].duplicated().any():

            raise ValueError(
                "Previsoes duplicadas."
            )

        probabilities = data[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)

        y_true = data[
            "target"
        ].to_numpy(dtype=int)

        metrics, _, _, _ = (
            evaluate_probabilities(
                y_true,
                probabilities,
            )
        )

        summary = {
            "scenario": rows["scenario"].iloc[0],

            "method": method,

            "folds": len(rows),

            "evaluation_matches": len(data),

            **metrics,

            "accuracy_mean": float(
                rows["accuracy"].mean()
            ),

            "accuracy_std": float(
                rows["accuracy"].std(ddof=0)
            ),

            "log_loss_mean": float(
                rows["log_loss"].mean()
            ),

            "log_loss_std": float(
                rows["log_loss"].std(ddof=0)
            ),

            "brier_score_mean": float(
                rows["brier_score"].mean()
            ),

            "macro_ece_mean": float(
                rows["macro_ece"].mean()
            ),

            "macro_mce_mean": float(
                rows["macro_mce"].mean()
            ),

            "temperature_mean": float(
                rows["temperature"].mean()
            ),

            "elapsed_seconds_total": float(
                rows["elapsed_seconds"].sum()
            ),
        }

        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)

    original = summary_df[
        summary_df["method"] == "original"
    ].iloc[0]

    summary_df["log_loss_improvement"] = (
        original["log_loss"]
        - summary_df["log_loss"]
    )

    summary_df["brier_improvement"] = (
        original["brier_score"]
        - summary_df["brier_score"]
    )

    summary_df["ece_improvement"] = (
        original["macro_ece"]
        - summary_df["macro_ece"]
    )

    summary_df = summary_df.sort_values(
        [
            "log_loss",
            "brier_score",
            "macro_ece",
        ]
    ).reset_index(drop=True)

    return summary_df


# ==========================================================
# EXPERIMENTO PRINCIPAL
# ==========================================================

def run_calibration_experiment(
    use_warmup=False,
):

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    dataset = load_oof_predictions(
        use_warmup=use_warmup
    )

    folds = create_calibration_folds(
        dataset
    )

    start = time.perf_counter()

    print("=" * 65)

    print(
        "PREDICTGOAL - EXPERIMENTOS DE CALIBRACAO"
    )

    print("=" * 65)

    print("\nCenario:", scenario)

    print("Metodos:", len(CALIBRATION_METHODS))

    print("Folds:", len(folds))

    print(
        "Avaliacoes planejadas:",
        len(CALIBRATION_METHODS) * len(folds),
    )

    print("Teste final reservado: Sim")

    rows = []

    details = []

    prediction_frames = []

    for method in CALIBRATION_METHODS:

        print("\n" + "-" * 65)

        print("Metodo:", method)

        for fold in folds:

            row, detail, predictions = (
                evaluate_calibration_fold(
                    fold,
                    method,
                    scenario,
                )
            )

            rows.append(row)

            details.append(detail)

            prediction_frames.append(
                predictions
            )

            print(
                "Fold:",
                row["fold"],
                "- Temporada:",
                row["evaluation_season"],
            )

            print(
                "Amostras de calibracao:",
                row["calibration_matches"],
            )

            print(
                "Amostras de avaliacao:",
                row["evaluation_matches"],
            )

            print(
                "Acuracia:",
                f"{row['accuracy']:.2%}",
            )

            print(
                "Log Loss:",
                f"{row['log_loss']:.6f}",
            )

            print(
                "Brier Score:",
                f"{row['brier_score']:.6f}",
            )

            print(
                "Macro ECE:",
                f"{row['macro_ece']:.6f}",
            )

            print(
                "Empates corretos:",
                row["draw_correct"],
                "/",
                row["draw_actual"],
            )

            print(
                "Temperatura:",
                f"{row['temperature']:.6f}",
            )

    fold_results = pd.DataFrame(rows)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    expected_predictions = (
        EXPECTED_EVALUATION_MATCHES
        * len(CALIBRATION_METHODS)
    )

    if len(predictions) != expected_predictions:

        raise ValueError(
            "Total de previsoes inconsistente."
        )

    if predictions.duplicated(
        subset=["method", "match_id"]
    ).any():

        raise ValueError(
            "Previsoes duplicadas por metodo."
        )

    reference = predictions[
        predictions["method"] == "original"
    ].sort_values("match_id")

    for method in CALIBRATION_METHODS:

        comparison = predictions[
            predictions["method"] == method
        ].sort_values("match_id")

        if not np.array_equal(
            reference["match_id"].to_numpy(),
            comparison["match_id"].to_numpy(),
        ):

            raise ValueError(
                "Metodos avaliaram partidas diferentes."
            )

        if not np.array_equal(
            reference["target"].to_numpy(),
            comparison["target"].to_numpy(),
        ):

            raise ValueError(
                "Resultados reais inconsistentes."
            )

    summary = summarize_calibration_results(
        fold_results,
        predictions,
    )

    elapsed = time.perf_counter() - start

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    folds_path = (
        REPORTS_DIR
        / f"calibration_folds_{scenario}.csv"
    )

    summary_path = (
        REPORTS_DIR
        / f"calibration_summary_{scenario}.csv"
    )

    predictions_path = (
        REPORTS_DIR
        / f"calibration_predictions_{scenario}.csv"
    )

    report_path = (
        REPORTS_DIR
        / f"calibration_report_{scenario}.json"
    )

    fold_results.to_csv(
        folds_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    report = {
        "scenario": scenario,

        "methods": len(CALIBRATION_METHODS),

        "folds": len(folds),

        "completed_evaluations": len(fold_results),

        "evaluation_matches_per_method": (
            EXPECTED_EVALUATION_MATCHES
        ),

        "total_predictions": len(predictions),

        "n_bins": N_BINS,

        "elapsed_seconds": elapsed,

        "best_method": (
            summary.iloc[0]["method"]
        ),

        "summary": summary.to_dict(
            orient="records"
        ),

        "fold_details": details,

        "external_validation_used": False,

        "test_used": False,
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    columns = [
        "method",
        "accuracy",
        "log_loss",
        "brier_score",
        "macro_ece",
        "macro_mce",
        "f1_macro",
        "draw_correct",
        "log_loss_improvement",
    ]

    print("\n" + "=" * 65)

    print("RANKING DOS CALIBRADORES")

    print("=" * 65)

    print(
        summary[columns]
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nMelhor metodo:",
        summary.iloc[0]["method"],
    )

    print(
        "Avaliacoes concluidas:",
        len(fold_results),
    )

    print(
        "Previsoes armazenadas:",
        len(predictions),
    )

    print(
        "Tempo total:",
        f"{elapsed:.2f}s",
    )

    print(
        "Validacao externa utilizada: Nao"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print("\nArquivos gerados:")

    for path in [
        folds_path,
        summary_path,
        predictions_path,
        report_path,
    ]:

        print(
            path.name,
            "-",
            path.stat().st_size,
            "bytes",
        )

    print(
        "\nExperimentos concluidos com sucesso!"
    )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Experimentos temporais de calibracao"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    args = parser.parse_args()

    run_calibration_experiment(
        use_warmup=args.warmup
    )


if __name__ == "__main__":
    main()
