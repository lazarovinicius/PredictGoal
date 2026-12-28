import time
import json

from backend.experiments.v2.config import (
    REPORTS_DIR,
)

from backend.experiments.v2.finalist_config import (
    FINALISTS,
    BASELINE,
)

from backend.experiments.v2.finalist_data import (
    load_finalist_data,
)

from backend.experiments.v2.finalist_evaluation import (
    generate_predictions,
    evaluate_candidates,
    build_prediction_report,
)

from backend.experiments.v2.freeze_finalist_protocol import (
    verify_frozen_protocol,
    calculate_sha256,
    PROTOCOL_FILE,
)


RANKING_FILE = (
    REPORTS_DIR / "finalist_validation_ranking.csv"
)

PREDICTIONS_FILE = (
    REPORTS_DIR / "finalist_validation_predictions.csv"
)

SUMMARY_FILE = (
    REPORTS_DIR / "finalist_validation_summary.json"
)


def run_validation():

    start = time.perf_counter()

    verify_frozen_protocol()

    for path in (
        RANKING_FILE,
        PREDICTIONS_FILE,
        SUMMARY_FILE,
    ):

        if path.exists():
            raise FileExistsError(
                f"Relatorio ja existente: {path}"
            )

    data = load_finalist_data("validation")

    candidates = [
        *FINALISTS,
        BASELINE["name"],
    ]

    print("=" * 60)
    print("PREDICTGOAL - VALIDACAO FINALISTA V2")
    print("=" * 60)

    print("Treinamento:", len(data["training"]))
    print("Validacao:", len(data["evaluation"]))
    print("Features:", len(data["feature_columns"]))
    print("Candidatos:", len(candidates))

    results = generate_predictions(
        data,
        candidates,
    )

    ranking = evaluate_candidates(
        data,
        results,
    )

    predictions = build_prediction_report(
        data,
        results,
    )

    if len(ranking) != 7:
        raise ValueError("Ranking incompleto.")

    if len(predictions) != 2660:
        raise ValueError("Previsoes incompletas.")

    if predictions.duplicated(
        ["candidate", "match_id"]
    ).any():
        raise ValueError("Previsoes duplicadas.")

    return save_reports(
        data,
        results,
        ranking,
        predictions,
        start,
    )

def save_reports(
    data,
    results,
    ranking,
    predictions,
    start,
):

    eligible = ranking[
        ranking["candidate"].isin(FINALISTS)
    ]

    winner = eligible.iloc[0]

    baseline = ranking.loc[
        ranking["candidate"] == BASELINE["name"]
    ].iloc[0]

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking.to_csv(
        RANKING_FILE,
        index=False,
    )

    predictions.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    summary = {
        "stage": "validation",
        "season": "2023-24",
        "protocol_sha256": calculate_sha256(
            PROTOCOL_FILE
        ),
        "training_matches": len(data["training"]),
        "validation_matches": len(data["evaluation"]),
        "features": len(data["feature_columns"]),
        "finalists": len(FINALISTS),
        "prediction_records": len(predictions),
        "selected_candidate": str(winner["candidate"]),
        "selection_metric": "log_loss",
        "selected_log_loss": float(winner["log_loss"]),
        "selected_accuracy": float(winner["accuracy"]),
        "selected_brier_score": float(winner["brier_score"]),
        "baseline_log_loss": float(baseline["log_loss"]),
        "beats_baseline_log_loss": bool(
            winner["log_loss"] < baseline["log_loss"]
        ),
        "dixon_coles_refits": results["dc_refits"],
        "execution_times": results["execution_times"],
        "ranking_sha256": calculate_sha256(RANKING_FILE),
        "predictions_sha256": calculate_sha256(
            PREDICTIONS_FILE
        ),
        "test_executed": False,
        "elapsed_seconds": time.perf_counter() - start,
    }

    SUMMARY_FILE.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nRANKING FINAL")

    print(
        ranking[
            [
                "rank",
                "candidate",
                "accuracy",
                "log_loss",
                "brier_score",
                "f1_macro",
                "draw_recall",
            ]
        ].to_string(index=False)
    )

    print("\nSelecionado:", winner["candidate"])
    print("Previsoes:", len(predictions))
    print("Tempo total:", summary["elapsed_seconds"])
    print("[OK] Relatorios salvos")

    return summary


if __name__ == "__main__":
    run_validation()