import hashlib
import json
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import joblib

from backend.ml.config import (
    DATA_DIR,
    DATASET_PATH,
    REPORTS_DIR,
    CLASS_ORDER,
    EXPECTED_FEATURES,
    TRAIN_SEASONS,
    VALIDATION_SEASONS,
    TEST_SEASONS,
    IMPUTATION_STRATEGY,
    ADD_MISSING_INDICATORS,
)

from backend.ml.model_selection import (
    FINAL_CANDIDATE_PARAMS,
)

from backend.ml.split_data import (
    load_dataset,
    get_feature_columns,
)


MODEL_VERSION = "1.0.0"

MODEL_NAME = "random_forest_optimized"

FINAL_SCENARIO = "normal"

FINAL_CALIBRATION = "original"

FINAL_TRAIN_SEASONS = (
    TRAIN_SEASONS + VALIDATION_SEASONS
)

FINAL_TEST_SEASONS = TEST_SEASONS

EXPECTED_FINAL_TRAIN = 3040

EXPECTED_FINAL_TEST = 760

FREEZE_PATH = (
    REPORTS_DIR / "frozen_model_config.json"
)

AUDIT_PATH = (
    REPORTS_DIR / "historical_audit_report.json"
)

SELECTION_PATH = (
    REPORTS_DIR / "model_selection_report.json"
)

HISTORICAL_PATH = (
    DATA_DIR / "historical_matches.csv"
)


# ==========================================================
# IDENTIFICACAO DOS ARQUIVOS
# ==========================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):

    if not path.exists():

        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ==========================================================
# VALIDACAO DA AUDITORIA
# ==========================================================

def validate_historical_audit():

    report = load_json(AUDIT_PATH)

    if report["audit_approved"] is not True:

        raise ValueError(
            "Auditoria historica nao aprovada."
        )

    if report["historical_matches"] != 3800:

        raise ValueError(
            "Quantidade historica incorreta."
        )

    if report["audit_matches"] != 3800:

        raise ValueError(
            "Quantidade auditada incorreta."
        )

    totals = report["totals"]

    expected = {
        "matched": 3800,
        "date_matches": 3800,
        "score_matches": 3800,
        "result_matches": 3800,
        "complete_matches": 3800,
        "date_differences": 0,
        "score_differences": 0,
        "result_differences": 0,
        "missing_in_audit": 0,
        "missing_in_historical": 0,
    }

    for key, value in expected.items():

        if totals.get(key) != value:

            raise ValueError(
                f"Auditoria inconsistente: {key}"
            )

    if report["historical_data_modified"]:

        raise ValueError(
            "Dados modificados durante auditoria."
        )

    if report["model_evaluated"]:

        raise ValueError(
            "Modelo avaliado durante auditoria."
        )

    if report["odds_used"]:

        raise ValueError(
            "Odds utilizadas durante auditoria."
        )

    return report


# ==========================================================
# VALIDACAO DA SELECAO DO MODELO
# ==========================================================

def validate_model_selection():

    report = load_json(SELECTION_PATH)

    if report["test_used"] is not False:

        raise ValueError(
            "Teste final utilizado anteriormente."
        )

    best = report["best_random_forest"]

    if best["scenario"] != FINAL_SCENARIO:

        raise ValueError(
            "Cenario selecionado inconsistente."
        )

    if best["model"] != MODEL_NAME:

        raise ValueError(
            "Modelo selecionado inconsistente."
        )

    if (
        report["candidate_parameters"]
        != FINAL_CANDIDATE_PARAMS
    ):

        raise ValueError(
            "Hiperparametros inconsistentes."
        )

    if report["calibration"] != FINAL_CALIBRATION:

        raise ValueError(
            "Calibracao inconsistente."
        )

    return report


# ==========================================================
# DIVISAO DEFINITIVA
# ==========================================================

def prepare_final_split():

    dataset = load_dataset()

    features = get_feature_columns(dataset)

    train = dataset[
        dataset["season"].isin(
            FINAL_TRAIN_SEASONS
        )
    ].copy()

    test = dataset[
        dataset["season"].isin(
            FINAL_TEST_SEASONS
        )
    ].copy()

    if len(train) != EXPECTED_FINAL_TRAIN:

        raise ValueError(
            "Quantidade final de treino incorreta."
        )

    if len(test) != EXPECTED_FINAL_TEST:

        raise ValueError(
            "Quantidade final de teste incorreta."
        )

    if len(features) != EXPECTED_FEATURES:

        raise ValueError(
            "Quantidade de features incorreta."
        )

    if "target" in features:

        raise ValueError(
            "Target presente nas features."
        )

    if train["date"].max() >= test["date"].min():

        raise ValueError(
            "Vazamento temporal detectado."
        )

    if (
        set(train["match_id"])
        & set(test["match_id"])
    ):

        raise ValueError(
            "Partidas compartilhadas."
        )

    if set(train["target"]) != set(CLASS_ORDER):

        raise ValueError(
            "Classes ausentes no treino."
        )

    if len(train) + len(test) != len(dataset):

        raise ValueError(
            "Partidas nao utilizadas na divisao."
        )

    return {
        "train": train,
        "test": test,
        "feature_columns": features,
    }


# ==========================================================
# CONGELAMENTO DA CONFIGURACAO
# ==========================================================

def freeze_model():

    if FREEZE_PATH.exists():

        raise FileExistsError(
            "Configuracao ja congelada. "
            "Nao sobrescreva automaticamente."
        )

    validate_historical_audit()

    selection = validate_model_selection()

    split = prepare_final_split()

    train = split["train"]

    test = split["test"]

    features = split["feature_columns"]

    best = selection["best_random_forest"]

    configuration = {
        "model_version": MODEL_VERSION,

        "model_name": MODEL_NAME,

        "scenario": FINAL_SCENARIO,

        "league": "Premier League",

        "frozen_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "configuration_frozen": True,

        "parameters": FINAL_CANDIDATE_PARAMS,

        "calibration": FINAL_CALIBRATION,

        "feature_count": len(features),

        "feature_columns": features,

        "class_order": CLASS_ORDER,

        "preprocessing": {
            "imputation": IMPUTATION_STRATEGY,
            "missing_indicators": (
                ADD_MISSING_INDICATORS
            ),
            "scaling": False,
        },

        "train_seasons": list(
            FINAL_TRAIN_SEASONS
        ),

        "test_seasons": list(
            FINAL_TEST_SEASONS
        ),

        "train_matches": len(train),

        "test_matches": len(test),

        "train_start": str(
            train["date"].min().date()
        ),

        "train_end": str(
            train["date"].max().date()
        ),

        "test_start": str(
            test["date"].min().date()
        ),

        "test_end": str(
            test["date"].max().date()
        ),

        "historical_audit_approved": True,

        "development_validation": {
            "season": "2023-24",
            "accuracy": best["accuracy"],
            "log_loss": best["log_loss"],
            "brier_score": best["brier_score"],
            "macro_ece": best["macro_ece"],
            "f1_macro": best["f1_macro"],
        },

        "dataset_sha256": calculate_sha256(
            DATASET_PATH
        ),

        "historical_sha256": calculate_sha256(
            HISTORICAL_PATH
        ),

        "audit_report_sha256": calculate_sha256(
            AUDIT_PATH
        ),

        "selection_report_sha256": calculate_sha256(
            SELECTION_PATH
        ),

        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },

        "known_limitations": [
            "Baixo recall da classe empate.",
            "Modelo restrito a Premier League.",
            "Mudancas de desempenho entre temporadas.",
            "Classificacao reconstruida sem punicoes.",
        ],

        "model_trained": False,

        "test_used": False,
    }

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with FREEZE_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("=" * 65)
    print("PREDICTGOAL - CONGELAMENTO DO MODELO")
    print("=" * 65)

    print("\nModelo:", MODEL_NAME)

    print("Versao:", MODEL_VERSION)

    print("Cenario:", FINAL_SCENARIO)

    print("Calibracao:", FINAL_CALIBRATION)

    print("Features:", len(features))

    print("Auditoria aprovada: Sim")

    print("\nTREINAMENTO DEFINITIVO")

    print("Partidas:", len(train))

    print("Temporadas:", FINAL_TRAIN_SEASONS)

    print("Inicio:", configuration["train_start"])

    print("Fim:", configuration["train_end"])

    print("\nTESTE FINAL RESERVADO")

    print("Partidas:", len(test))

    print("Temporadas:", FINAL_TEST_SEASONS)

    print("Inicio:", configuration["test_start"])

    print("Fim:", configuration["test_end"])

    print("\nIDENTIFICACAO DOS DADOS")

    print(
        "SHA-256 do dataset:",
        configuration["dataset_sha256"],
    )

    print(
        "SHA-256 do historico:",
        configuration["historical_sha256"],
    )

    print("\nConfiguracao congelada: Sim")

    print("Modelo treinado: Nao")

    print("Teste final utilizado: Nao")

    print("\nArquivo gerado:", FREEZE_PATH)

    print(
        "Tamanho:",
        FREEZE_PATH.stat().st_size,
        "bytes",
    )

    print(
        "\nCongelamento concluido com sucesso!"
    )

    return configuration


# ==========================================================
# VERIFICACAO DA CONFIGURACAO CONGELADA
# ==========================================================

def verify_frozen_configuration():

    configuration = load_json(FREEZE_PATH)

    if configuration["configuration_frozen"] is not True:

        raise ValueError(
            "Configuracao nao congelada."
        )

    checks = {
        "dataset_sha256": DATASET_PATH,
        "historical_sha256": HISTORICAL_PATH,
        "audit_report_sha256": AUDIT_PATH,
        "selection_report_sha256": SELECTION_PATH,
    }

    for key, path in checks.items():

        current_hash = calculate_sha256(path)

        if configuration[key] != current_hash:

            raise ValueError(
                f"Arquivo alterado: {path.name}"
            )

    if (
        configuration["parameters"]
        != FINAL_CANDIDATE_PARAMS
    ):

        raise ValueError(
            "Hiperparametros alterados."
        )

    split = prepare_final_split()

    if (
        configuration["feature_columns"]
        != split["feature_columns"]
    ):

        raise ValueError(
            "Lista de features alterada."
        )

    if configuration["scenario"] != FINAL_SCENARIO:

        raise ValueError(
            "Cenario alterado."
        )

    if configuration["calibration"] != FINAL_CALIBRATION:

        raise ValueError(
            "Calibracao alterada."
        )

    if configuration["train_seasons"] != list(
        FINAL_TRAIN_SEASONS
    ):

        raise ValueError(
            "Temporadas de treino alteradas."
        )

    if configuration["test_seasons"] != list(
        FINAL_TEST_SEASONS
    ):

        raise ValueError(
            "Temporadas de teste alteradas."
        )

    validate_historical_audit()

    validate_model_selection()

    return True


if __name__ == "__main__":

    freeze_model()
