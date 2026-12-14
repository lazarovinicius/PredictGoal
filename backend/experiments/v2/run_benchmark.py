import time

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from backend.experiments.v2.config import (
    REPORTS_DIR,
    N_JOBS,
    CLASS_ORDER,
)

from backend.experiments.v2.data_service import (
    load_experiment_data,
    create_temporal_folds,
)

from backend.experiments.v2.candidate_models import (
    create_candidate_models,
)

from backend.experiments.v2.evaluation import (
    evaluate_predictions,
)


def predict_probabilities(model, X):
    probabilities = np.asarray(
        model.predict_proba(X),
        dtype=np.float64,
    )

    classes = list(model.classes_)

    if set(classes) != set(CLASS_ORDER):
        raise ValueError("Classes do modelo invalidas.")

    indices = [
        classes.index(label)
        for label in CLASS_ORDER
    ]

    probabilities = probabilities[:, indices]

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilidades nao finitas.")

    if (probabilities < 0).any():
        raise ValueError("Probabilidades negativas.")

    if (probabilities > 1).any():
        raise ValueError("Probabilidades acima de 1.")

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True,
    )

    if not np.allclose(
        row_sums,
        1.0,
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError(
            "Soma das probabilidades invalida."
        )

    probabilities = probabilities / row_sums

    return probabilities


def run_benchmark():
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset, features = load_experiment_data()

    folds = create_temporal_folds(
        dataset,
        features,
    )

    model_names = list(
        create_candidate_models().keys()
    )

    total = len(model_names) * len(folds)

    results = []
    errors = []
    completed = 0

    start = time.perf_counter()

    print("=" * 70)
    print("PREDICTGOAL - BENCHMARK V2")
    print("=" * 70)
    print(f"Modelos: {len(model_names)}")
    print(f"Folds: {len(folds)}")
    print(f"Treinamentos: {total}")
    print(f"Features: {len(features)}")
    print(f"Threads: {N_JOBS}")
    print("=" * 70)

    for fold in folds:

        models = create_candidate_models()

        for name, model in models.items():

            completed += 1

            print(
                f"\n[{completed}/{total}] "
                f"{name} | {fold['season']}",
                flush=True,
            )

            fit_start = time.perf_counter()

            try:
                with threadpool_limits(
                    limits=N_JOBS
                ):
                    model.fit(
                        fold["X_train"],
                        fold["y_train"],
                    )

                    fit_seconds = (
                        time.perf_counter() - fit_start
                    )

                    train_probabilities = (
                        predict_probabilities(
                            model,
                            fold["X_train"],
                        )
                    )

                    validation_probabilities = (
                        predict_probabilities(
                            model,
                            fold["X_validation"],
                        )
                    )

                train_metrics = evaluate_predictions(
                    fold["y_train"],
                    train_probabilities,
                )

                val_metrics = evaluate_predictions(
                    fold["y_validation"],
                    validation_probabilities,
                )

                gap = (
                    train_metrics["accuracy"]
                    - val_metrics["accuracy"]
                )

                result = {
                    "model": name,
                    "season": fold["season"],
                    "train_matches": fold["train_matches"],
                    "validation_matches": (
                        fold["validation_matches"]
                    ),
                    "train_accuracy": (
                        train_metrics["accuracy"]
                    ),
                    "accuracy_gap": gap,
                    "fit_seconds": fit_seconds,
                    **val_metrics,
                }

                results.append(result)

                print(
                    f"Acuracia: "
                    f"{val_metrics['accuracy']:.2%}"
                )

                print(
                    f"F1 Macro: "
                    f"{val_metrics['f1_macro']:.6f}"
                )

                print(
                    f"Log Loss: "
                    f"{val_metrics['log_loss']:.6f}"
                )

                print(
                    f"Brier Score: "
                    f"{val_metrics['brier_score']:.6f}"
                )

                print(
                    f"Recall empates: "
                    f"{val_metrics['draw_recall']:.2%}"
                )

                print(
                    f"Tempo: {fit_seconds:.2f}s"
                )

            except Exception as error:

                errors.append({
                    "model": name,
                    "season": fold["season"],
                    "error": str(error),
                })

                print(
                    f"ERRO: {error}",
                    flush=True,
                )

            pd.DataFrame(results).to_csv(
                REPORTS_DIR / "benchmark_folds.csv",
                index=False,
            )

            pd.DataFrame(
                errors,
                columns=["model", "season", "error"],
            ).to_csv(
                REPORTS_DIR / "benchmark_errors.csv",
                index=False,
            )

    if not results:
        raise RuntimeError(
            "Nenhum treinamento concluido."
        )

    results_df = pd.DataFrame(results)

    ranking = (
        results_df
        .groupby("model")
        .agg(
            folds=("season", "count"),
            accuracy=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy=(
                "balanced_accuracy", "mean"
            ),
            f1_macro=("f1_macro", "mean"),
            log_loss=("log_loss", "mean"),
            brier_score=("brier_score", "mean"),
            draw_recall=("draw_recall", "mean"),
            predicted_draws=("predicted_draws", "sum"),
            actual_draws=("actual_draws", "sum"),
            train_accuracy=("train_accuracy", "mean"),
            accuracy_gap=("accuracy_gap", "mean"),
            correct_predictions=(
                "correct_predictions", "sum"
            ),
            fit_seconds=("fit_seconds", "sum"),
        )
        .reset_index()
    )

    ranking = ranking[
        ranking["folds"] == len(folds)
    ].copy()

    ranking = ranking.sort_values(
        ["log_loss", "brier_score", "accuracy"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    ranking.to_csv(
        REPORTS_DIR / "benchmark_ranking.csv",
        index=False,
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("RANKING FINAL - VALIDACAO TEMPORAL")
    print("=" * 70)

    columns = [
        "rank",
        "model",
        "accuracy",
        "f1_macro",
        "log_loss",
        "brier_score",
        "draw_recall",
        "accuracy_gap",
    ]

    print(
        ranking[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(f"\nTreinamentos concluidos: {len(results)}")
    print(f"Treinamentos com erro: {len(errors)}")
    print(f"Modelos elegiveis: {len(ranking)}")
    print(f"Tempo total: {elapsed:.2f}s")
    print(f"Relatorios: {REPORTS_DIR}")


if __name__ == "__main__":
    run_benchmark()