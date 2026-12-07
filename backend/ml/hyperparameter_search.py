import argparse
import json
import time

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid

from backend.ml.config import (
    RANDOM_FOREST_PARAMS,
    REPORTS_DIR,
)

from backend.ml.preprocessing import (
    create_model_pipeline,
)

from backend.ml.temporal_validation import (
    prepare_temporal_folds,
)

from backend.ml.cross_validation import (
    evaluate_fold_model,
    summarize_results,
)


# ==========================================================
# ESPACO DE BUSCA
# ==========================================================

PARAMETER_GRID = {
    "max_depth": [4, 6, 8, 10],

    "min_samples_leaf": [5, 10, 20],

    "max_features": ["sqrt", 0.3],

    "class_weight": [
        None,
        "balanced",
        {0: 1.0, 1: 1.25, 2: 1.0},
    ],
}


def create_parameter_candidates():

    candidates = []

    for index, changes in enumerate(
        ParameterGrid(PARAMETER_GRID),
        start=1,
    ):

        params = dict(
            RANDOM_FOREST_PARAMS
        )

        params.update(changes)

        candidates.append(
            {
                "candidate_id": (
                    f"rf_{index:03d}"
                ),
                "params": params,
            }
        )

    if len(candidates) != 72:

        raise ValueError(
            "Quantidade incorreta de candidatos."
        )

    return candidates


# ==========================================================
# VALIDACAO DOS PARAMETROS
# ==========================================================

def validate_candidates(candidates):

    identifiers = set()

    configurations = set()

    for candidate in candidates:

        candidate_id = candidate[
            "candidate_id"
        ]

        params = candidate["params"]

        if candidate_id in identifiers:

            raise ValueError(
                "Identificador duplicado."
            )

        identifiers.add(candidate_id)

        signature = json.dumps(
            params,
            sort_keys=True,
        )

        if signature in configurations:

            raise ValueError(
                "Configuracao duplicada."
            )

        configurations.add(signature)

        if params["n_estimators"] != 300:

            raise ValueError(
                "Quantidade incorreta de arvores."
            )

        if params["min_samples_leaf"] < 5:

            raise ValueError(
                "Folha com limite invalido."
            )

    return True


# ==========================================================
# TREINAMENTO DE UM CANDIDATO
# ==========================================================

def evaluate_candidate(candidate, folds):

    candidate_id = candidate[
        "candidate_id"
    ]

    params = candidate["params"]

    rows = []

    for fold in folds:

        model = create_model_pipeline(
            RandomForestClassifier(
                **params
            ),
            scale=False,
        )

        row, matrix = evaluate_fold_model(
            candidate_id,
            model,
            fold,
        )

        row["confusion_matrix"] = matrix

        rows.append(row)

    results = pd.DataFrame(rows)

    summary = summarize_results(
        results
    )

    result = summary.iloc[0].to_dict()

    result["candidate_id"] = (
        candidate_id
    )

    result["scenario"] = (
        "warmup"
        if folds[0]["use_warmup"]
        else "normal"
    )

    result["max_depth"] = (
        params["max_depth"]
    )

    result["min_samples_leaf"] = (
        params["min_samples_leaf"]
    )

    result["max_features"] = (
        str(params["max_features"])
    )

    weight = params["class_weight"]

    if weight is None:

        weight_name = "none"

    elif isinstance(weight, dict):

        weight_name = "partial"

    else:

        weight_name = str(weight)

    result["class_weight"] = (
        weight_name
    )

    result["params"] = json.dumps(
        params,
        sort_keys=True,
    )

    return result, rows


# ==========================================================
# SALVAMENTO DOS RESULTADOS
# ==========================================================

def save_results(
    summaries,
    fold_results,
    scenario,
    elapsed,
    complete,
    quick,
):

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        f"{scenario}_quick"
        if quick
        else scenario
    )

    summary_path = (
        REPORTS_DIR
        / f"search_summary_{suffix}.csv"
    )

    folds_path = (
        REPORTS_DIR
        / f"search_folds_{suffix}.csv"
    )

    report_path = (
        REPORTS_DIR
        / f"search_report_{suffix}.json"
    )

    summary_df = pd.DataFrame(
        summaries
    ).sort_values(
        [
            "log_loss_mean",
            "brier_score_mean",
        ]
    ).reset_index(drop=True)

    folds_df = pd.DataFrame(
        fold_results
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    folds_df.to_csv(
        folds_path,
        index=False,
    )

    report = {
        "scenario": scenario,

        "quick_mode": quick,

        "complete": complete,

        "completed_candidates": (
            len(summary_df)
        ),

        "completed_trainings": (
            len(folds_df)
        ),

        "elapsed_seconds": elapsed,

        "best_candidate": (
            summary_df.iloc[0].to_dict()
        ),

        "results": summary_df.to_dict(
            orient="records"
        ),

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

    return summary_df


# ==========================================================
# BUSCA DE HIPERPARAMETROS
# ==========================================================

def run_search(
    use_warmup=False,
    quick=False,
):

    scenario = (
        "warmup"
        if use_warmup
        else "normal"
    )

    candidates = (
        create_parameter_candidates()
    )

    validate_candidates(
        candidates
    )

    if quick:

        # Tres configuracoes para testar
        # o funcionamento antes da busca.

        candidates = [
            candidates[0],
            candidates[len(candidates) // 2],
            candidates[-1],
        ]

    folds = prepare_temporal_folds(
        use_warmup=use_warmup
    )

    total_candidates = len(candidates)

    summaries = []

    fold_results = []

    start = time.perf_counter()

    print("=" * 65)

    print(
        "PREDICTGOAL - OTIMIZACAO DO RANDOM FOREST"
    )

    print("=" * 65)

    print("\nCenario:", scenario)

    print("Modo rapido:", quick)

    print(
        "Configuracoes:",
        total_candidates,
    )

    print(
        "Total de treinamentos:",
        total_candidates * len(folds),
    )

    print("Teste final reservado: Sim")

    for index, candidate in enumerate(
        candidates,
        start=1,
    ):

        result, rows = evaluate_candidate(
            candidate,
            folds,
        )

        summaries.append(result)

        fold_results.extend(rows)

        elapsed = (
            time.perf_counter() - start
        )

        remaining = (
            elapsed / index
            * (total_candidates - index)
        )

        best = min(
            summaries,
            key=lambda item: (
                item["log_loss_mean"]
            ),
        )

        print("\n" + "-" * 65)

        print(
            f"[{index}/{total_candidates}] "
            f"{candidate['candidate_id']}"
        )

        print(
            "Profundidade:",
            result["max_depth"],
        )

        print(
            "Minimo por folha:",
            result["min_samples_leaf"],
        )

        print(
            "Max features:",
            result["max_features"],
        )

        print(
            "Balanceamento:",
            result["class_weight"],
        )

        print(
            f"Acuracia media: "
            f"{result['accuracy_mean'] * 100:.2f}%"
        )

        print(
            f"Log Loss media: "
            f"{result['log_loss_mean']:.6f}"
        )

        print(
            f"F1 Macro medio: "
            f"{result['f1_macro_mean'] * 100:.2f}%"
        )

        print(
            f"Empates corretos: "
            f"{result['draw_correct_total']}/"
            f"{result['draw_actual_total']}"
        )

        print(
            f"Gap treino-validacao: "
            f"{result['accuracy_gap_mean'] * 100:.2f} p.p."
        )

        print(
            f"Melhor Log Loss ate agora: "
            f"{best['log_loss_mean']:.6f}"
        )

        print(
            f"Tempo restante estimado: "
            f"{remaining / 60:.2f} minutos"
        )

        # Salva resultados a cada candidato.
        # Se houver interrupcao, os resultados
        # concluidos permanecem disponiveis.

        summary = save_results(
            summaries=summaries,
            fold_results=fold_results,
            scenario=scenario,
            elapsed=elapsed,
            complete=(
                index == total_candidates
            ),
            quick=quick,
        )

    expected_trainings = (
        total_candidates * len(folds)
    )

    if len(fold_results) != expected_trainings:

        raise ValueError(
            "Quantidade incorreta de treinamentos."
        )

    print("\n" + "=" * 65)

    print("TOP 10 CONFIGURACOES")

    print("=" * 65)

    columns = [
        "candidate_id",
        "max_depth",
        "min_samples_leaf",
        "max_features",
        "class_weight",
        "accuracy_mean",
        "log_loss_mean",
        "brier_score_mean",
        "f1_macro_mean",
        "draw_correct_total",
        "accuracy_gap_mean",
    ]

    print(
        summary[columns]
        .head(10)
        .round(6)
        .to_string(index=False)
    )

    print("\nMELHOR CONFIGURACAO")

    print(
        json.dumps(
            json.loads(
                summary.iloc[0]["params"]
            ),
            indent=4,
        )
    )

    print(
        "\nConfiguracoes avaliadas:",
        len(summary),
    )

    print(
        "Treinamentos concluidos:",
        len(fold_results),
    )

    print(
        f"Tempo total: "
        f"{(time.perf_counter() - start):.2f}s"
    )

    print(
        "Validacao externa utilizada: Nao"
    )

    print(
        "Teste final utilizado: Nao"
    )

    print(
        "\nOtimizacao concluida com sucesso!"
    )

    return summary


# ==========================================================
# EXECUCAO
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Otimizacao do Random Forest"
        )
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    run_search(
        use_warmup=args.warmup,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
