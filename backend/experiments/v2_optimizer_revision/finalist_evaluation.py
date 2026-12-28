import time

import pandas as pd

from backend.features.build_features import (
    load_matches,
)

from backend.experiments.v2.finalist_config import (
    FINALISTS,
    BASELINE,
)

from backend.experiments.v2.finalist_models import (
    train_ml_finalist,
    predict_ml_finalist,
    combine_hybrid_predictions,
)

from backend.experiments.v2_optimizer_revision.finalist_dixon_coles import (
    predict_dynamic_dixon_coles,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)

from backend.experiments.v2.draw_diagnostics import (
    diagnose_draws,
)


ML_CANDIDATES = (
    "rf_v2_013",
    "rf_v2_007",
    "et_v2_004",
    "hierarchical_et",
)


def generate_predictions(data, candidates):

    predictions = {}
    execution_times = {}

    required = set(candidates)

    if "hybrid_rf_dc" in required:

        required.update([
            "rf_v2_013",
            "dc_dynamic_0.0019_14d",
        ])

    ml_candidates = (
        *ML_CANDIDATES,
        BASELINE["name"],
    )

    for name in ml_candidates:

        if name not in required:
            continue

        start = time.perf_counter()

        print(f"Treinando: {name}", flush=True)

        model = train_ml_finalist(
            name,
            data["X_train"],
            data["y_train"],
        )

        predictions[name] = predict_ml_finalist(
            name,
            model,
            data["X_evaluation"],
        )

        execution_times[name] = (
            time.perf_counter() - start
        )

        print(
            f"[OK] {name} | "
            f"{execution_times[name]:.2f}s",
            flush=True,
        )

        del model

        dc_name = "dc_dynamic_0.0019_14d"

    cutoffs = None
    refits = 0

    if dc_name in required:

        start = time.perf_counter()

        print(
            "Executando Dixon-Coles dinamico...",
            flush=True,
        )

        matches = load_matches()

        matches = matches.loc[
            matches["date"]
            <= data["evaluation"]["date"].max()
        ]

        probabilities, cutoffs, refits = (
            predict_dynamic_dixon_coles(
                matches,
                data["evaluation"],
            )
        )

        predictions[dc_name] = probabilities

        execution_times[dc_name] = (
            time.perf_counter() - start
        )

        print(
            f"[OK] Dixon-Coles | "
            f"Atualizacoes: {refits} | "
            f"{execution_times[dc_name]:.2f}s",
            flush=True,
        )

    if "hybrid_rf_dc" in required:

        start = time.perf_counter()

        predictions["hybrid_rf_dc"] = (
            combine_hybrid_predictions(
                predictions["rf_v2_013"],
                predictions[dc_name],
            )
        )

        execution_times["hybrid_rf_dc"] = (
            time.perf_counter() - start
        )

        print("[OK] Modelo hibrido", flush=True)

    return {
        "predictions": {
            name: predictions[name]
            for name in candidates
        },
        "execution_times": execution_times,
        "dc_cutoffs": cutoffs,
        "dc_refits": refits,
    }

def evaluate_candidates(data, results):

    records = []

    targets = data["y_evaluation"].to_numpy()

    for name, probabilities in results["predictions"].items():

        metrics = evaluate_predictions(
            targets,
            probabilities,
        )

        diagnostics = diagnose_draws(
            targets,
            probabilities,
        )

        metrics.pop("confusion_matrix")

        records.append({
            "candidate": name,
            "matches": len(targets),
            **metrics,
            "draw_auc": diagnostics["draw_auc"],
            "draw_brier_score": diagnostics["draw_brier_score"],
            "mean_draw_probability": diagnostics["mean_draw_probability"],
            "actual_draw_rate": diagnostics["actual_draw_rate"],
            "elapsed_seconds": results["execution_times"][name],
        })

    ranking = pd.DataFrame(records)

    ranking = ranking.sort_values(
        [
            "log_loss",
            "brier_score",
            "accuracy",
            "f1_macro",
            "candidate",
        ],
        ascending=[
            True,
            True,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    return ranking

def build_prediction_report(data, results):

    metadata = data["evaluation"][
        [
            "match_id",
            "season",
            "date",
            "home_team",
            "away_team",
            "target",
        ]
    ].reset_index(drop=True)

    reports = []

    for name, probabilities in results["predictions"].items():

        report = metadata.copy()

        report.insert(
            0,
            "candidate",
            name,
        )

        report["away_probability"] = probabilities[:, 0]
        report["draw_probability"] = probabilities[:, 1]
        report["home_probability"] = probabilities[:, 2]

        report["predicted_target"] = probabilities.argmax(
            axis=1
        )

        report["correct"] = (
            report["predicted_target"]
            == report["target"]
        )

        report["dc_model_cutoff"] = None

        if name in (
            "dc_dynamic_0.0019_14d",
            "hybrid_rf_dc",
        ):

            report["dc_model_cutoff"] = results["dc_cutoffs"]

        reports.append(report)

    return pd.concat(
        reports,
        ignore_index=True,
    )