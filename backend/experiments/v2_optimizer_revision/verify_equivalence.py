import numpy as np
import pandas as pd
import json
import hashlib
from backend.features.build_features import load_matches

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.finalist_data import (
    load_finalist_data,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)

from backend.experiments.v2_retrospective.freeze_test_protocol import (
    verify_test_protocol,
)

from backend.experiments.v2_optimizer_revision.finalist_dixon_coles import (
    predict_dynamic_dixon_coles,
)

CANDIDATE = "dc_dynamic_0.0019_14d"

TOLERANCE = 1e-10

PROBABILITY_COLUMNS = [
    "away_probability",
    "draw_probability",
    "home_probability",
]


def main():

    verify_test_protocol()

    data = load_finalist_data("validation")

    evaluation = data["evaluation"]

    original = pd.read_csv(
        REPORTS_DIR / "finalist_validation_predictions.csv"
    )

    original = original.loc[
        original["candidate"] == CANDIDATE
    ].set_index("match_id")

    if len(original) != 380 or not original.index.is_unique:
        raise ValueError("Previsoes originais invalidas.")

    original = original.loc[
        evaluation["match_id"]
    ]

    expected = original[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    matches = load_matches()

    matches = matches.loc[
        matches["date"] <= evaluation["date"].max()
    ]

    print("Executando validacao revisada...")

    revised, cutoffs, refits = predict_dynamic_dixon_coles(
        matches,
        evaluation,
    )

    difference = np.abs(expected - revised)

    equivalent = np.allclose(
        expected,
        revised,
        atol=TOLERANCE,
        rtol=0,
    )

    same_classes = np.array_equal(
        expected.argmax(axis=1),
        revised.argmax(axis=1),
    )

    same_cutoffs = (
        original["dc_model_cutoff"].tolist()
        == cutoffs
    )

    targets = data["y_evaluation"].to_numpy()

    original_metrics = evaluate_predictions(
        targets,
        expected,
    )

    revised_metrics = evaluate_predictions(
        targets,
        revised,
    )

    print("\nCOMPARACAO NUMERICA")
    print("Partidas:", len(revised))
    print("Atualizacoes:", refits)
    print("Diferenca maxima:", difference.max())
    print("Diferenca media:", difference.mean())
    print("Probabilidades equivalentes:", equivalent)
    print("Classes identicas:", same_classes)
    print("Datas de corte identicas:", same_cutoffs)

    for metric in (
        "accuracy",
        "log_loss",
        "brier_score",
        "f1_macro",
    ):

        print(
            metric,
            "| Original:", original_metrics[metric],
            "| Revisado:", revised_metrics[metric],
        )

    if not (
        equivalent
        and same_classes
        and same_cutoffs
        and refits == 18
    ):
        raise ValueError("Equivalencia nao confirmada.")

    report = {
        "revision": "2.0.1",
        "candidate": CANDIDATE,
        "validation_season": "2023-24",
        "matches": len(revised),
        "refits": refits,
        "original_maxfun": 15000,
        "revised_maxfun": 100000,
        "maxiter": 500,
        "ftol": 1e-10,
        "tolerance": TOLERANCE,
        "maximum_difference": float(difference.max()),
        "mean_difference": float(difference.mean()),
        "equivalent": bool(equivalent),
        "same_classes": bool(same_classes),
        "same_cutoffs": bool(same_cutoffs),
        "original_metrics": original_metrics,
        "revised_metrics": revised_metrics,
        "original_predictions_sha256": hashlib.sha256(
            (
                REPORTS_DIR
                / "finalist_validation_predictions.csv"
            ).read_bytes()
        ).hexdigest(),
        "test_completed": False,
        "hyperparameter_search": False,
    }

    output = (
        REPORTS_DIR
        / "optimizer_revision"
        / "validation_equivalence.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    with output.open("x", encoding="utf-8") as file:
        file.write(content)

    print("[OK] Relatorio de equivalencia salvo")

    print("[OK] Equivalencia numerica confirmada")


if __name__ == "__main__":
    main()