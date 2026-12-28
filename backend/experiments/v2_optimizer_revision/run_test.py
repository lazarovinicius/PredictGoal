import time
import json

import pandas as pd

from backend.experiments.v2.finalist_data import (
    load_finalist_data,
)

from backend.experiments.v2_optimizer_revision.finalist_evaluation import (
    generate_predictions,
    evaluate_candidates,
    build_prediction_report,
)

from backend.experiments.v2_optimizer_revision.config import *

from backend.experiments.v2_optimizer_revision.freeze_revision_protocol import (
    verify_revision_protocol,
)


def run_test():

    start = time.perf_counter()

    verify_revision_protocol()

    for path in (
        TEST_METRICS_FILE,
        TEST_PREDICTIONS_FILE,
        TEST_SUMMARY_FILE,
        TEST_SEASON_METRICS_FILE,
    ):

        if path.exists():
            raise FileExistsError(
                f"Relatorio ja existente: {path}"
            )

    data = load_finalist_data("test")

    if len(data["training"]) != EXPECTED_TRAIN_MATCHES:
        raise ValueError("Historico inicial invalido.")

    if len(data["evaluation"]) != EXPECTED_TEST_MATCHES:
        raise ValueError("Quantidade de partidas invalida.")

    if len(data["feature_columns"]) != EXPECTED_FEATURES:
        raise ValueError("Features invalidas.")

    if set(data["evaluation"]["season"]) != set(TEST_SEASONS):
        raise ValueError("Temporadas invalidas.")

    candidates = [
        SELECTED_CANDIDATE,
        BASELINE_CANDIDATE,
    ]

    print("=" * 60)
    print("PREDICTGOAL V2.0.1 - TESTE RETROSPECTIVO REVISADO")
    print("=" * 60)

    print("Modelo:", SELECTED_CANDIDATE)
    print("Historico inicial:", len(data["training"]))
    print("Partidas avaliadas:", len(data["evaluation"]))

    results = generate_predictions(
        data,
        candidates,
    )

    metrics = evaluate_candidates(
        data,
        results,
    )

    predictions = build_prediction_report(
        data,
        results,
    )

    return data, results, metrics, predictions, start

def evaluate_by_season(data, results):

    reports = []

    for season in TEST_SEASONS:

        mask = (
            data["evaluation"]["season"] == season
        ).to_numpy()

        if mask.sum() != 380:
            raise ValueError("Temporada incompleta.")

        season_data = {
            "y_evaluation": data["y_evaluation"].iloc[mask],
        }

        season_results = {
            "predictions": {
                name: probabilities[mask]
                for name, probabilities
                in results["predictions"].items()
            },
            "execution_times": results["execution_times"],
        }

        metrics = evaluate_candidates(
            season_data,
            season_results,
        )

        metrics = metrics.drop(
            columns=["rank", "elapsed_seconds"]
        )

        metrics.insert(
            0,
            "season",
            season,
        )

        reports.append(metrics)

    return pd.concat(
        reports,
        ignore_index=True,
    )

def validate_test_predictions(data, predictions):

    if len(predictions) != 1520:
        raise ValueError("Quantidade de previsoes invalida.")

    if predictions.duplicated(
        ["candidate", "match_id"]
    ).any():
        raise ValueError("Previsoes duplicadas.")

    expected_ids = set(
        data["evaluation"]["match_id"]
    )

    for candidate in (
        SELECTED_CANDIDATE,
        BASELINE_CANDIDATE,
    ):

        subset = predictions.loc[
            predictions["candidate"] == candidate
        ]

        if set(subset["match_id"]) != expected_ids:
            raise ValueError("Partidas divergentes.")

    dc = predictions.loc[
        predictions["candidate"] == SELECTED_CANDIDATE
    ].copy()

    dates = pd.to_datetime(dc["date"])

    cutoffs = pd.to_datetime(
        dc["dc_model_cutoff"],
        errors="raise",
    )

    if cutoffs.isna().any():
        raise ValueError("Datas de corte ausentes.")

    if (cutoffs > dates).any():
        raise ValueError("Vazamento temporal.")

    age = (dates - cutoffs).dt.days

    if (age >= 14).any():
        raise ValueError("Atualizacao Dixon-Coles atrasada.")

    print("[OK] 1520 previsoes verificadas")
    print("[OK] Partidas sem duplicidade")
    print("[OK] Datas de corte verificadas")
    print("[OK] Intervalos de atualizacao verificados")

def save_test_reports(
    data,
    results,
    metrics,
    predictions,
    season_metrics,
    start,
):

    from backend.experiments.v2.freeze_finalist_protocol import (
        calculate_sha256,
    )

    TEST_REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(
        TEST_METRICS_FILE,
        index=False,
    )

    predictions.to_csv(
        TEST_PREDICTIONS_FILE,
        index=False,
    )

    season_metrics.to_csv(
        TEST_SEASON_METRICS_FILE,
        index=False,
    )

    selected = metrics.loc[
        metrics["candidate"] == SELECTED_CANDIDATE
    ].iloc[0]

    baseline = metrics.loc[
        metrics["candidate"] == BASELINE_CANDIDATE
    ].iloc[0]

    summary = {
        "revision": "2.0.1",
        "original_test_protocol_sha256": ORIGINAL_TEST_PROTOCOL_SHA256,
        "optimizer_revision": True,
        "original_maxfun": ORIGINAL_MAXFUN,
        "revised_maxfun": REVISED_MAXFUN,
        "revision_reason": REVISION_REASON,
        "validation_equivalence_sha256": calculate_sha256(
            EQUIVALENCE_FILE
        ),
        "previous_test_attempt_failed": True,
        "stage": "test",
        "test_type": TEST_TYPE,
        "protocol_sha256": calculate_sha256(
            TEST_PROTOCOL_FILE
        ),
        "original_protocol_sha256": ORIGINAL_PROTOCOL_SHA256,
        "selected_candidate": SELECTED_CANDIDATE,
        "test_seasons": list(TEST_SEASONS),
        "initial_training_matches": len(data["training"]),
        "test_matches": len(data["evaluation"]),
        "prediction_records": len(predictions),
        "accuracy": float(selected["accuracy"]),
        "log_loss": float(selected["log_loss"]),
        "brier_score": float(selected["brier_score"]),
        "f1_macro": float(selected["f1_macro"]),
        "draw_recall": float(selected["draw_recall"]),
        "correct_predictions": int(
            selected["correct_predictions"]
        ),
        "baseline_accuracy": float(baseline["accuracy"]),
        "baseline_log_loss": float(baseline["log_loss"]),
        "beats_baseline_log_loss": bool(
            selected["log_loss"] < baseline["log_loss"]
        ),
        "dixon_coles_refits": results["dc_refits"],
        "model_changed": False,
        "hyperparameters_changed": False,
        "prospective_evaluation_required": True,
        "metrics_sha256": calculate_sha256(
            TEST_METRICS_FILE
        ),
        "predictions_sha256": calculate_sha256(
            TEST_PREDICTIONS_FILE
        ),
        "season_metrics_sha256": calculate_sha256(
            TEST_SEASON_METRICS_FILE
        ),
        "elapsed_seconds": time.perf_counter() - start,
    }

    TEST_SUMMARY_FILE.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("[OK] Relatorios retrospectivos salvos")

    return summary

def main():

    data, results, metrics, predictions, start = run_test()

    validate_test_predictions(
        data,
        predictions,
    )

    season_metrics = evaluate_by_season(
        data,
        results,
    )

    if len(metrics) != 2:
        raise ValueError("Metricas gerais incompletas.")

    if len(season_metrics) != 4:
        raise ValueError("Metricas por temporada incompletas.")

    verify_revision_protocol()

    summary = save_test_reports(
        data,
        results,
        metrics,
        predictions,
        season_metrics,
        start,
    )

    columns = [
        "candidate",
        "accuracy",
        "log_loss",
        "brier_score",
        "f1_macro",
        "draw_recall",
    ]

    print("\nRESULTADO GERAL")

    print(
        metrics[columns].to_string(index=False)
    )

    print("\nRESULTADO POR TEMPORADA")

    print(
        season_metrics[
            ["season", *columns]
        ].to_string(index=False)
    )

    print("\nModelo preservado:", SELECTED_CANDIDATE)
    print("Acertos:", summary["correct_predictions"])
    print("Atualizacoes:", summary["dixon_coles_refits"])
    print("Tempo total:", summary["elapsed_seconds"])
    print("[OK] Teste retrospectivo concluido")


if __name__ == "__main__":
    main()