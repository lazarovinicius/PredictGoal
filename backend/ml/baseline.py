import argparse
import json
import time
import warnings

import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from backend.ml.config import (
    RANDOM_STATE,
    REPORTS_DIR,
)

from backend.ml.split_data import (
    prepare_ml_data,
)

from backend.ml.preprocessing import (
    create_model_pipeline,
)

from backend.ml.metrics import (
    evaluate_model,
    print_metrics,
    print_confusion_matrix,
)


# ==========================================================
# MODELOS DE REFERENCIA
# ==========================================================

def create_baseline_models():

    return {
        "dummy_majority": DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_STATE,
        ),

        "dummy_prior": DummyClassifier(
            strategy="prior",
            random_state=RANDOM_STATE,
        ),

        "logistic_regression": create_model_pipeline(
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                random_state=RANDOM_STATE,
                solver="lbfgs",
            ),
            scale=True,
        ),
    }


# ==========================================================
# TREINAMENTO E AVALIACAO
# ==========================================================

def train_baselines(use_warmup=False):

    data = prepare_ml_data(
        use_warmup=use_warmup
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]

    models = create_baseline_models()

    results = {}

    print("=" * 65)
    print("PREDICTGOAL - MODELOS DE REFERENCIA")
    print("=" * 65)

    print(
        "\nAquecimento:",
        "ATIVADO" if use_warmup else "DESATIVADO",
    )

    print("Partidas de treino:", len(X_train))
    print("Partidas de validacao:", len(X_validation))
    print("Caracteristicas:", X_train.shape[1])

    print("Teste final reservado: Sim")

    for name, model in models.items():

        print("\n" + "=" * 65)
        print("MODELO:", name)
        print("=" * 65)

        start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter(
                "always",
                ConvergenceWarning,
            )

            model.fit(
                X_train,
                y_train,
            )

        training_time = (
            time.perf_counter() - start
        )

        convergence_warnings = [
            str(w.message)
            for w in captured
            if issubclass(
                w.category,
                ConvergenceWarning,
            )
        ]

        if convergence_warnings:

            print(
                "ATENCAO: aviso de convergencia."
            )

            for message in convergence_warnings:
                print(message)

        evaluation = evaluate_model(
            model,
            X_validation,
            y_validation,
        )

        print(
            f"\nTempo de treinamento: "
            f"{training_time:.4f}s"
        )

        print("\nMETRICAS DE VALIDACAO")

        print_metrics(
            evaluation["metrics"]
        )

        print_confusion_matrix(
            evaluation["confusion_matrix"]
        )

        results[name] = {
            "training_seconds": training_time,
            "metrics": evaluation["metrics"],
            "confusion_matrix": (
                evaluation["confusion_matrix"]
            ),
            "classification_report": (
                evaluation["classification_report"]
            ),
            "convergence_warnings": (
                convergence_warnings
            ),
        }

    # ======================================================
    # COMPARACAO
    # ======================================================

    comparison = pd.DataFrame(
        [
            {
                "model": name,
                **result["metrics"],
                "training_seconds": (
                    result["training_seconds"]
                ),
            }
            for name, result in results.items()
        ]
    )

    comparison = comparison.sort_values(
        "log_loss"
    ).reset_index(drop=True)

    print("\n" + "=" * 65)
    print("COMPARACAO DOS MODELOS")
    print("=" * 65)

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    print(
        "\nMelhor Log Loss entre as referencias:",
        comparison.iloc[0]["model"],
    )

    # ======================================================
    # SALVAMENTO DOS RELATORIOS
    # ======================================================

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    json_path = (
        REPORTS_DIR
        / f"baseline_{scenario}.json"
    )

    csv_path = (
        REPORTS_DIR
        / f"baseline_{scenario}.csv"
    )

    report = {
        "scenario": scenario,
        "random_state": RANDOM_STATE,
        "train_matches": len(X_train),
        "validation_matches": len(X_validation),
        "original_features": X_train.shape[1],
        "test_used": False,
        "results": results,
    }

    with json_path.open(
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

    comparison.to_csv(
        csv_path,
        index=False,
    )

    print("\nRelatorio JSON:", json_path)
    print("Relatorio CSV:", csv_path)

    print(
        "\nModelos de referencia treinados "
        "com sucesso!"
    )

    return results


# ==========================================================
# EXECUCAO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Treinamento dos modelos de "
            "referencia do PredictGoal"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    args = parser.parse_args()

    train_baselines(
        use_warmup=args.warmup
    )


if __name__ == "__main__":
    main()
