import json

import pandas as pd

from backend.experiments.v2.config import REPORTS_DIR

from backend.experiments.v2.finalist_config import FINALISTS

from backend.experiments.v2.freeze_finalist_protocol import (
    verify_frozen_protocol,
    calculate_sha256,
    PROTOCOL_FILE,
)

from backend.experiments.v2_retrospective.config import (
    ORIGINAL_PROTOCOL_SHA256,
    SELECTED_CANDIDATE,
)


def verify_original_selection():

    protocol = verify_frozen_protocol()

    if calculate_sha256(PROTOCOL_FILE) != ORIGINAL_PROTOCOL_SHA256:
        raise ValueError("Protocolo original divergente.")

    summary_file = (
        REPORTS_DIR / "finalist_validation_summary.json"
    )

    ranking_file = (
        REPORTS_DIR / "finalist_validation_ranking.csv"
    )

    predictions_file = (
        REPORTS_DIR / "finalist_validation_predictions.csv"
    )

    summary = json.loads(
        summary_file.read_text(encoding="utf-8")
    )

    if summary["protocol_sha256"] != ORIGINAL_PROTOCOL_SHA256:
        raise ValueError("Protocolo da selecao divergente.")

    if summary["selected_candidate"] != SELECTED_CANDIDATE:
        raise ValueError("Modelo selecionado divergente.")

    if summary["selection_metric"] != "log_loss":
        raise ValueError("Criterio de selecao divergente.")

    if summary["test_executed"] is not False:
        raise ValueError("Estado original do teste invalido.")

    if calculate_sha256(ranking_file) != summary["ranking_sha256"]:
        raise ValueError("Ranking alterado.")

    if calculate_sha256(predictions_file) != summary["predictions_sha256"]:
        raise ValueError("Previsoes alteradas.")

    ranking = pd.read_csv(ranking_file)

    eligible = ranking.loc[
        ranking["candidate"].isin(FINALISTS)
    ].sort_values(
        ["log_loss", "brier_score", "accuracy", "f1_macro", "candidate"],
        ascending=[True, True, False, False, True],
    )

    if len(eligible) != 6:
        raise ValueError("Finalistas incompletos.")

    if eligible["candidate"].duplicated().any():
        raise ValueError("Finalistas duplicados.")

    if eligible.iloc[0]["candidate"] != SELECTED_CANDIDATE:
        raise ValueError("Vencedor divergente.")

    if protocol["finalists"][SELECTED_CANDIDATE] != FINALISTS[SELECTED_CANDIDATE]:
        raise ValueError("Configuracao do vencedor alterada.")

    print("[OK] Selecao original preservada")
    print("[OK] Ranking e previsoes integros")
    print("[OK] Configuracao do vencedor preservada")
    print("Modelo autorizado:", SELECTED_CANDIDATE)

    return summary