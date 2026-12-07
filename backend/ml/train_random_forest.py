import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from backend.ml.config import (
    RANDOM_STATE,
    RANDOM_FOREST_PARAMS,
    MODELS_DIR,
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
# CRIACAO DO RANDOM FOREST
# ==========================================================

def create_random_forest():

    classifier = RandomForestClassifier(
        **RANDOM_FOREST_PARAMS
    )

    return create_model_pipeline(
        classifier,
        scale=False,
    )


# ==========================================================
# IMPORTANCIA DAS CARACTERISTICAS
# ==========================================================

def get_feature_importance(
    pipeline,
    original_features,
):

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps[
        "model"
    ]

    feature_names = (
        preprocessor.get_feature_names_out(
            original_features
        )
    )

    importances = model.feature_importances_

    if len(feature_names) != len(importances):

        raise ValueError(
            "Importancias inconsistentes."
        )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )

    importance_df = (
        importance_df.sort_values(
            "importance",
            ascending=False,
        ).reset_index(drop=True)
    )

    return importance_df


# ==========================================================
# TREINAMENTO
# ==========================================================

def train_random_forest(use_warmup=False):

    data = prepare_ml_data(
        use_warmup=use_warmup
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]

    feature_columns = list(
        data["feature_columns"]
    )

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    print("=" * 65)
    print("PREDICTGOAL - RANDOM FOREST")
    print("=" * 65)

    print("\nCenario:", scenario)
    print("Partidas de treino:", len(X_train))
    print("Partidas de validacao:", len(X_validation))
    print("Caracteristicas originais:", len(feature_columns))
    print("Teste final reservado: Sim")

    print("\nPARAMETROS DO MODELO")
    print("-" * 50)

    for name, value in RANDOM_FOREST_PARAMS.items():

        print(f"{name}: {value}")

    pipeline = create_random_forest()

    print("\nIniciando treinamento...")

    start = time.perf_counter()

    pipeline.fit(
        X_train,
        y_train,
    )

    training_seconds = (
        time.perf_counter() - start
    )

    print(
        f"Treinamento concluido em "
        f"{training_seconds:.4f}s"
    )

    # ======================================================
    # AVALIACAO DO TREINAMENTO
    # ======================================================

    train_evaluation = evaluate_model(
        pipeline,
        X_train,
        y_train,
    )

    print("\n" + "=" * 65)
    print("METRICAS DE TREINAMENTO")
    print("=" * 65)

    print_metrics(
        train_evaluation["metrics"]
    )

    # ======================================================
    # AVALIACAO DA VALIDACAO
    # ======================================================

    validation_evaluation = evaluate_model(
        pipeline,
        X_validation,
        y_validation,
    )

    print("\n" + "=" * 65)
    print("METRICAS DE VALIDACAO")
    print("=" * 65)

    print_metrics(
        validation_evaluation["metrics"]
    )

    print_confusion_matrix(
        validation_evaluation[
            "confusion_matrix"
        ]
    )

    # ======================================================
    # DIFERENCA ENTRE TREINO E VALIDACAO
    # ======================================================

    train_accuracy = train_evaluation[
        "metrics"
    ]["accuracy"]

    validation_accuracy = validation_evaluation[
        "metrics"
    ]["accuracy"]

    accuracy_gap = (
        train_accuracy
        - validation_accuracy
    )

    log_loss_gap = (
        validation_evaluation["metrics"]["log_loss"]
        - train_evaluation["metrics"]["log_loss"]
    )

    print("\n" + "=" * 65)
    print("ANALISE DE GENERALIZACAO")
    print("=" * 65)

    print(
        f"Acuracia de treino: "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Acuracia de validacao: "
        f"{validation_accuracy * 100:.2f}%"
    )

    print(
        f"Diferenca de acuracia: "
        f"{accuracy_gap * 100:.2f} pontos percentuais"
    )

    print(
        f"Diferenca de Log Loss: "
        f"{log_loss_gap:.6f}"
    )

    # ======================================================
    # IMPORTANCIA DAS CARACTERISTICAS
    # ======================================================

    importance_df = get_feature_importance(
        pipeline,
        feature_columns,
    )

    print("\n" + "=" * 65)
    print("20 CARACTERISTICAS MAIS IMPORTANTES")
    print("=" * 65)

    print(
        importance_df.head(20)
        .round(6)
        .to_string(index=False)
    )

    # ======================================================
    # COMPARACAO COM AS REFERENCIAS
    # ======================================================

    baseline_path = (
        REPORTS_DIR
        / f"baseline_{scenario}.csv"
    )

    rf_row = {
        "model": "random_forest",
        **validation_evaluation["metrics"],
        "training_seconds": training_seconds,
    }

    comparison = pd.DataFrame(
        [rf_row]
    )

    if baseline_path.exists():

        baseline_df = pd.read_csv(
            baseline_path
        )

        comparison = pd.concat(
            [
                baseline_df,
                comparison,
            ],
            ignore_index=True,
        )

    comparison = (
        comparison.sort_values(
            "log_loss"
        ).reset_index(drop=True)
    )

    print("\n" + "=" * 65)
    print("COMPARACAO DOS MODELOS")
    print("=" * 65)

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    print(
        "\nMelhor modelo por Log Loss:",
        comparison.iloc[0]["model"],
    )

    # ======================================================
    # SALVAMENTO DO MODELO CANDIDATO
    # ======================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODELS_DIR
        / f"random_forest_{scenario}.joblib"
    )

    artifact = {
        "pipeline": pipeline,
        "model_name": "random_forest",
        "scenario": scenario,
        "feature_columns": feature_columns,
        "classes": [
            int(label)
            for label in pipeline.classes_
        ],
        "random_state": RANDOM_STATE,
        "parameters": RANDOM_FOREST_PARAMS,
        "validation_metrics": (
            validation_evaluation["metrics"]
        ),
        "test_used": False,
    }

    joblib.dump(
        artifact,
        model_path,
        compress=3,
    )

    # ======================================================
    # TESTE DE CARREGAMENTO
    # ======================================================

    loaded = joblib.load(
        model_path
    )

    sample = X_validation.head(10)

    original_probabilities = (
        pipeline.predict_proba(sample)
    )

    loaded_probabilities = (
        loaded["pipeline"]
        .predict_proba(sample)
    )

    reload_ok = np.allclose(
        original_probabilities,
        loaded_probabilities,
    )

    if not reload_ok:

        raise ValueError(
            "Modelo carregado apresenta "
            "previsoes diferentes."
        )

    # ======================================================
    # SALVAMENTO DOS RELATORIOS
    # ======================================================

    report = {
        "model": "random_forest",
        "scenario": scenario,
        "random_state": RANDOM_STATE,
        "parameters": RANDOM_FOREST_PARAMS,
        "training_seconds": training_seconds,
        "train_matches": len(X_train),
        "validation_matches": len(X_validation),
        "original_features": len(feature_columns),
        "transformed_features": len(importance_df),
        "train_metrics": (
            train_evaluation["metrics"]
        ),
        "validation_metrics": (
            validation_evaluation["metrics"]
        ),
        "confusion_matrix": (
            validation_evaluation[
                "confusion_matrix"
            ]
        ),
        "classification_report": (
            validation_evaluation[
                "classification_report"
            ]
        ),
        "accuracy_gap": accuracy_gap,
        "log_loss_gap": log_loss_gap,
        "reload_ok": bool(reload_ok),
        "test_used": False,
    }

    report_path = (
        REPORTS_DIR
        / f"random_forest_{scenario}.json"
    )

    importance_path = (
        REPORTS_DIR
        / f"feature_importance_{scenario}.csv"
    )

    comparison_path = (
        REPORTS_DIR
        / f"comparison_{scenario}.csv"
    )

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

    importance_df.to_csv(
        importance_path,
        index=False,
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("ARQUIVOS GERADOS")
    print("=" * 65)

    print("Modelo:", model_path)
    print("Relatorio:", report_path)
    print("Importancias:", importance_path)
    print("Comparacao:", comparison_path)

    print(
        "\nModelo salvo e recarregado:",
        reload_ok,
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "\nRandom Forest treinado com sucesso!"
    )

    return report


# ==========================================================
# EXECUCAO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Random Forest do PredictGoal"
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    args = parser.parse_args()

    train_random_forest(
        use_warmup=args.warmup
    )


if __name__ == "__main__":
    main()
