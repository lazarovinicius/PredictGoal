import json
import re
import time
import unicodedata

from io import BytesIO

import pandas as pd
import requests

from backend.ml.config import DATA_DIR, REPORTS_DIR


HISTORICAL_PATH = DATA_DIR / "historical_matches.csv"

START_YEAR = 2016
END_YEAR = 2025

EXPECTED_MATCHES = 3800
MATCHES_PER_SEASON = 380

BASE_URL = "https://www.football-data.co.uk/mmz4281"

SOURCE_COLUMNS = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
]

MATCH_KEYS = [
    "season",
    "home_key",
    "away_key",
]


# ==========================================================
# NORMALIZACAO DOS NOMES
# ==========================================================

TEAM_ALIASES = {
    "man united": "manchester united",
    "man utd": "manchester united",
    "man city": "manchester city",
    "newcastle": "newcastle united",
    "west ham": "west ham united",
    "tottenham": "tottenham hotspur",
    "spurs": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "leicester": "leicester city",
    "norwich": "norwich city",
    "swansea": "swansea city",
    "stoke": "stoke city",
    "hull": "hull city",
    "cardiff": "cardiff city",
    "huddersfield": "huddersfield town",
    "ipswich": "ipswich town",
    "leeds": "leeds united",
    "sheffield utd": "sheffield united",
    "sheff utd": "sheffield united",
    "west brom": "west bromwich albion",
    "west bromwich": "west bromwich albion",
    "nott m forest": "nottingham forest",
    "nottm forest": "nottingham forest",
    "nottingham": "nottingham forest",
    "brighton": "brighton and hove albion",
    "brighton hove albion": "brighton and hove albion",
    "luton": "luton town",
}


def normalize_team_key(name):

    if pd.isna(name):
        raise ValueError("Nome de clube ausente.")

    name = unicodedata.normalize(
        "NFKD",
        str(name),
    )

    name = "".join(
        char for char in name
        if not unicodedata.combining(char)
    )

    name = name.lower().strip()

    name = name.replace("&", " and ")

    name = re.sub(
        r"[^a-z0-9 ]",
        " ",
        name,
    )

    name = re.sub(
        r"\b(?:fc|afc)\b",
        "",
        name,
    )

    name = " ".join(name.split())

    return TEAM_ALIASES.get(name, name)


# ==========================================================
# VALIDACAO DOS PLACARES
# ==========================================================

def validate_scores(dataset, columns):

    for column in columns:

        values = pd.to_numeric(
            dataset[column],
            errors="raise",
        )

        if values.isna().any():
            raise ValueError(
                f"Placares ausentes: {column}"
            )

        if (
            (values < 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(
                f"Placares invalidos: {column}"
            )

        dataset[column] = values.astype(int)

    return dataset


def calculate_result(home_goals, away_goals):

    if home_goals > away_goals:
        return "H"

    if home_goals < away_goals:
        return "A"

    return "D"


# ==========================================================
# CARREGAMENTO DA BASE HISTORICA
# ==========================================================

def load_historical_data():

    if not HISTORICAL_PATH.exists():
        raise FileNotFoundError(
            HISTORICAL_PATH
        )

    dataset = pd.read_csv(HISTORICAL_PATH)

    if len(dataset) != EXPECTED_MATCHES:
        raise ValueError(
            "Quantidade historica incorreta."
        )

    dataset["date"] = pd.to_datetime(
        dataset["date"],
        errors="raise",
    ).dt.normalize()

    dataset["home_key"] = dataset[
        "home_team"
    ].map(normalize_team_key)

    dataset["away_key"] = dataset[
        "away_team"
    ].map(normalize_team_key)

    dataset = validate_scores(
        dataset,
        ["home_goals", "away_goals"],
    )

    if dataset.duplicated(MATCH_KEYS).any():
        raise ValueError(
            "Partidas historicas duplicadas."
        )

    calculated = [
        calculate_result(h, a)
        for h, a in zip(
            dataset["home_goals"],
            dataset["away_goals"],
        )
    ]

    if calculated != dataset["result"].tolist():
        raise ValueError(
            "Resultados historicos inconsistentes."
        )

    return dataset


# ==========================================================
# COLETA DA FONTE DE AUDITORIA
# ==========================================================

def download_audit_season(year):

    season = f"{year}-{str(year + 1)[-2:]}"

    season_code = (
        f"{str(year)[-2:]}"
        f"{str(year + 1)[-2:]}"
    )

    url = (
        f"{BASE_URL}/{season_code}/E0.csv"
    )

    response = requests.get(
        url,
        timeout=30,
    )

    response.raise_for_status()

    # Somente os campos necessarios para auditoria.
    # Nenhuma odd sera utilizada.

    dataset = pd.read_csv(
        BytesIO(response.content),
        usecols=SOURCE_COLUMNS,
    )

    # Remove apenas linhas completamente vazias.
    dataset = dataset.dropna(
        how="all",
        subset=SOURCE_COLUMNS,
    ).copy()

    if dataset[SOURCE_COLUMNS].isna().any().any():
        raise ValueError(
            f"Registros incompletos: {season}"
        )

    if len(dataset) != MATCHES_PER_SEASON:
        raise ValueError(
            f"Quantidade incorreta: {season}"
        )

    dataset = dataset.rename(columns={
        "Date": "audit_date",
        "HomeTeam": "audit_home_team",
        "AwayTeam": "audit_away_team",
        "FTHG": "audit_home_goals",
        "FTAG": "audit_away_goals",
        "FTR": "audit_result",
    })

    dataset["season"] = season

    dataset["audit_date"] = pd.to_datetime(
        dataset["audit_date"],
        format="mixed",
        dayfirst=True,
        errors="raise",
    ).dt.normalize()

    dataset["home_key"] = dataset[
        "audit_home_team"
    ].map(normalize_team_key)

    dataset["away_key"] = dataset[
        "audit_away_team"
    ].map(normalize_team_key)

    dataset = validate_scores(
        dataset,
        [
            "audit_home_goals",
            "audit_away_goals",
        ],
    )

    calculated = [
        calculate_result(h, a)
        for h, a in zip(
            dataset["audit_home_goals"],
            dataset["audit_away_goals"],
        )
    ]

    if calculated != dataset["audit_result"].tolist():
        raise ValueError(
            f"Resultados inconsistentes: {season}"
        )

    if dataset.duplicated(MATCH_KEYS).any():
        raise ValueError(
            f"Partidas duplicadas: {season}"
        )

    teams = set(dataset["home_key"]) | set(
        dataset["away_key"]
    )

    if len(teams) != 20:
        raise ValueError(
            f"Quantidade incorreta de clubes: {season}"
        )

    print(
        season,
        "- HTTP:", response.status_code,
        "- Partidas:", len(dataset),
        "- Clubes:", len(teams),
    )

    return dataset


def download_audit_data():

    datasets = []

    for year in range(
        START_YEAR,
        END_YEAR + 1,
    ):

        datasets.append(
            download_audit_season(year)
        )

    dataset = pd.concat(
        datasets,
        ignore_index=True,
    )

    if len(dataset) != EXPECTED_MATCHES:
        raise ValueError(
            "Total de auditoria incorreto."
        )

    if dataset.duplicated(MATCH_KEYS).any():
        raise ValueError(
            "Duplicatas na fonte de auditoria."
        )

    return dataset


# ==========================================================
# COMPARACAO ENTRE AS FONTES
# ==========================================================

def compare_datasets(historical, audit):

    comparison = historical.merge(
        audit,
        on=MATCH_KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    matched = comparison[
        comparison["_merge"] == "both"
    ].copy()

    matched["date_match"] = (
        matched["date"]
        == matched["audit_date"]
    )

    matched["home_goals_match"] = (
        matched["home_goals"]
        == matched["audit_home_goals"]
    )

    matched["away_goals_match"] = (
        matched["away_goals"]
        == matched["audit_away_goals"]
    )

    matched["score_match"] = (
        matched["home_goals_match"]
        & matched["away_goals_match"]
    )

    matched["result_match"] = (
        matched["result"]
        == matched["audit_result"]
    )

    matched["all_match"] = (
        matched["date_match"]
        & matched["score_match"]
        & matched["result_match"]
    )

    missing_in_audit = comparison[
        comparison["_merge"] == "left_only"
    ].copy()

    missing_in_historical = comparison[
        comparison["_merge"] == "right_only"
    ].copy()

    differences = matched[
        ~matched["all_match"]
    ].copy()

    return (
        matched,
        differences,
        missing_in_audit,
        missing_in_historical,
    )


# ==========================================================
# RESUMO POR TEMPORADA
# ==========================================================

def summarize_seasons(
    matched,
    missing_in_audit,
    missing_in_historical,
):

    rows = []

    for year in range(
        START_YEAR,
        END_YEAR + 1,
    ):

        season = (
            f"{year}-{str(year + 1)[-2:]}"
        )

        data = matched[
            matched["season"] == season
        ]

        rows.append({
            "season": season,

            "matched": len(data),

            "date_matches": int(
                data["date_match"].sum()
            ),

            "score_matches": int(
                data["score_match"].sum()
            ),

            "result_matches": int(
                data["result_match"].sum()
            ),

            "complete_matches": int(
                data["all_match"].sum()
            ),

            "date_differences": int(
                (~data["date_match"]).sum()
            ),

            "score_differences": int(
                (~data["score_match"]).sum()
            ),

            "result_differences": int(
                (~data["result_match"]).sum()
            ),

            "missing_in_audit": int(
                (
                    missing_in_audit["season"]
                    == season
                ).sum()
            ),

            "missing_in_historical": int(
                (
                    missing_in_historical["season"]
                    == season
                ).sum()
            ),
        })

    return pd.DataFrame(rows)


# ==========================================================
# EXECUCAO PRINCIPAL
# ==========================================================

def run_historical_audit():

    start = time.perf_counter()

    print("=" * 65)
    print("PREDICTGOAL - AUDITORIA HISTORICA")
    print("=" * 65)

    historical = load_historical_data()

    print(
        "\nPartidas historicas:",
        len(historical),
    )

    print("\nColetando fonte de auditoria...\n")

    audit = download_audit_data()

    print(
        "\nPartidas na fonte de auditoria:",
        len(audit),
    )

    historical_teams = set(
        historical["home_key"]
    ) | set(historical["away_key"])

    audit_teams = set(
        audit["home_key"]
    ) | set(audit["away_key"])

    only_historical = sorted(
        historical_teams - audit_teams
    )

    only_audit = sorted(
        audit_teams - historical_teams
    )

    print(
        "Clubes exclusivos da base historica:",
        only_historical,
    )

    print(
        "Clubes exclusivos da auditoria:",
        only_audit,
    )

    (
        matched,
        differences,
        missing_in_audit,
        missing_in_historical,
    ) = compare_datasets(
        historical,
        audit,
    )

    summary = summarize_seasons(
        matched,
        missing_in_audit,
        missing_in_historical,
    )

    totals = {
        column: int(summary[column].sum())
        for column in summary.columns
        if column != "season"
    }

    approved = (
        totals["matched"] == EXPECTED_MATCHES
        and totals["complete_matches"] == EXPECTED_MATCHES
        and totals["missing_in_audit"] == 0
        and totals["missing_in_historical"] == 0
    )

    print("\n" + "=" * 65)
    print("RESULTADOS POR TEMPORADA")
    print("=" * 65)

    print(
        summary.to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("RESULTADOS CONSOLIDADOS")
    print("=" * 65)

    for key, value in totals.items():
        print(f"{key}: {value}")

    if len(differences) > 0:

        columns = [
            "season",
            "home_team",
            "away_team",
            "date",
            "audit_date",
            "home_goals",
            "away_goals",
            "audit_home_goals",
            "audit_away_goals",
            "result",
            "audit_result",
        ]

        print("\nPRIMEIRAS DIVERGENCIAS:\n")

        print(
            differences[columns]
            .head(20)
            .to_string(index=False)
        )

    if len(missing_in_audit) > 0:

        print("\nPARTIDAS AUSENTES NA AUDITORIA:\n")

        print(
            missing_in_audit[
                MATCH_KEYS
            ].head(20).to_string(index=False)
        )

    if len(missing_in_historical) > 0:

        print("\nPARTIDAS AUSENTES NO HISTORICO:\n")

        print(
            missing_in_historical[
                MATCH_KEYS
            ].head(20).to_string(index=False)
        )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        REPORTS_DIR
        / "historical_audit_summary.csv"
    )

    report_path = (
        REPORTS_DIR
        / "historical_audit_report.json"
    )

    # Salva somente resultados agregados.
    # Nao redistribui a base da segunda fonte.

    summary.to_csv(
        summary_path,
        index=False,
    )

    elapsed = time.perf_counter() - start

    report = {
        "source": "Football-Data.co.uk",
        "historical_matches": len(historical),
        "audit_matches": len(audit),
        "seasons": 10,
        "totals": totals,
        "season_summary": summary.to_dict(
            orient="records"
        ),
        "only_historical_teams": only_historical,
        "only_audit_teams": only_audit,
        "audit_approved": approved,
        "historical_data_modified": False,
        "odds_used": False,
        "model_evaluated": False,
        "elapsed_seconds": elapsed,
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

    print(
        "\nAuditoria aprovada:",
        approved,
    )

    print(
        "Dados historicos modificados: Nao"
    )

    print(
        "Modelo avaliado: Nao"
    )

    print(
        "Odds utilizadas: Nao"
    )

    print(
        "Tempo total:",
        f"{elapsed:.2f}s",
    )

    print("\nRelatorios gerados:")

    for path in [
        summary_path,
        report_path,
    ]:

        print(
            path.name,
            "-",
            path.stat().st_size,
            "bytes",
        )

    return report


if __name__ == "__main__":

    run_historical_audit()
