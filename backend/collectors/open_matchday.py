from datetime import date
from io import BytesIO

import pandas as pd
import requests

from backend.collectors.openfootball import (
    BASE_DIR,
    CONFIG,
)

from backend.preprocessing.team_names import normalize_team


CURRENT_SEASON = int(
    CONFIG.get("CURRENT_SEASON", 2026)
)

SEASON_CODE = (
    f"{CURRENT_SEASON % 100:02d}"
    f"{(CURRENT_SEASON + 1) % 100:02d}"
)

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "oladeeayo/open-matchday/master/"
    "data/ENG_1_premier-league/"
)

DATA_DIR = (
    BASE_DIR
    / CONFIG.get("DATA_RAW_DIR", "data/raw")
    / "open_matchday"
    / "premier_league"
)

STATS_COLUMNS = [
    "home_shots",
    "away_shots",
    "home_target",
    "away_target",
    "home_corners",
    "away_corners",
    "home_fouls",
    "away_fouls",
    "home_yellow",
    "away_yellow",
    "home_red",
    "away_red",
]


def download_csv(filename):
    """Baixa e carrega um arquivo CSV."""

    url = BASE_URL + filename

    response = requests.get(
        url,
        timeout=60,
    )

    response.raise_for_status()

    df = pd.read_csv(
        BytesIO(response.content)
    )

    if df.empty:
        raise ValueError(
            f"Arquivo vazio: {filename}"
        )

    return df, response.content


def validate_data(results, fixtures):
    """Valida resultados e calendario."""

    required_results = {
        "gw",
        "date",
        "home",
        "away",
        "ft_home",
        "ft_away",
        "ft_result",
        "source",
        *STATS_COLUMNS,
    }

    required_fixtures = {
        "gw",
        "date",
        "home",
        "away",
    }

    missing_results = (
        required_results - set(results.columns)
    )

    missing_fixtures = (
        required_fixtures - set(fixtures.columns)
    )

    if missing_results or missing_fixtures:
        raise ValueError(
            f"Colunas ausentes: "
            f"{missing_results | missing_fixtures}"
        )

    results = results.copy()
    fixtures = fixtures.copy()

    combined = pd.concat(
        [results, fixtures],
        ignore_index=True,
    )

    if len(combined) != 380:
        raise ValueError(
            "Quantidade inesperada de partidas."
        )

    combined["home"] = combined["home"].map(
        normalize_team
    )

    combined["away"] = combined["away"].map(
        normalize_team
    )

    teams = (
        set(combined["home"])
        | set(combined["away"])
    )

    if len(teams) != 20:
        raise ValueError(
            "Quantidade inesperada de equipes."
        )

    if combined.duplicated(
        ["home", "away"]
    ).any():
        raise ValueError(
            "Partidas duplicadas encontradas."
        )

    if (combined["home"] == combined["away"]).any():
        raise ValueError(
            "Partida com equipes iguais."
        )

    home_counts = combined["home"].value_counts()
    away_counts = combined["away"].value_counts()

    for team in teams:
        if (
            home_counts.get(team, 0) != 19
            or away_counts.get(team, 0) != 19
        ):
            raise ValueError(
                f"Quantidade incorreta de jogos: {team}"
            )

    dates = pd.to_datetime(
        combined["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    if dates.isna().any():
        raise ValueError("Datas ausentes.")

    if not dates.dt.year.isin(
        [CURRENT_SEASON, CURRENT_SEASON + 1]
    ).all():
        raise ValueError(
            "Datas fora da temporada."
        )

    today = date.today()

    result_dates = pd.to_datetime(
        results["date"],
        format="%Y-%m-%d",
    ).dt.date

    if (result_dates > today).any():
        raise ValueError(
            "Partidas futuras com resultado."
        )

    for column in ["ft_home", "ft_away"]:
        values = pd.to_numeric(
            results[column],
            errors="raise",
        )

        if (
            values.isna().any()
            or (values < 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(
                f"Placares invalidos: {column}"
            )

        results[column] = values

    expected_results = results.apply(
        lambda row: (
            "H"
            if row["ft_home"] > row["ft_away"]
            else "A"
            if row["ft_home"] < row["ft_away"]
            else "D"
        ),
        axis=1,
    )

    if (
        results["ft_result"] != expected_results
    ).any():
        raise ValueError(
            "Resultados inconsistentes."
        )

    for column in STATS_COLUMNS:
        values = pd.to_numeric(
            results[column],
            errors="raise",
        ).dropna()

        if (
            (values < 0).any()
            or (values % 1 != 0).any()
        ):
            raise ValueError(
                f"Estatistica invalida: {column}"
            )

    fixture_dates = pd.to_datetime(
        fixtures["date"],
        format="%Y-%m-%d",
    ).dt.date

    past_fixtures = int(
        (fixture_dates < today).sum()
    )

    today_fixtures = int(
        (fixture_dates == today).sum()
    )

    future_fixtures = int(
        (fixture_dates > today).sum()
    )

    return {
        "teams": len(teams),
        "matches": len(combined),
        "past_fixtures": past_fixtures,
        "today_fixtures": today_fixtures,
        "future_fixtures": future_fixtures,
    }


def collect_open_matchday():

    print("=" * 55)
    print("PREDICTGOAL - COLETOR OPEN MATCHDAY")
    print("=" * 55)

    results_file = f"results_{SEASON_CODE}.csv"
    fixtures_file = f"fixtures_{SEASON_CODE}.csv"

    print("\nBaixando resultados...")

    results, results_content = download_csv(
        results_file
    )

    print("Baixando calendario...")

    fixtures, fixtures_content = download_csv(
        fixtures_file
    )

    print("Validando arquivos...")

    summary = validate_data(
        results,
        fixtures,
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserva os arquivos originais
    (DATA_DIR / results_file).write_bytes(
        results_content
    )

    (DATA_DIR / fixtures_file).write_bytes(
        fixtures_content
    )

    print("\n" + "=" * 55)
    print("RESUMO DA COLETA")
    print("=" * 55)

    print(
        f"Temporada: "
        f"{CURRENT_SEASON}/{CURRENT_SEASON + 1}"
    )

    print(f"Equipes: {summary['teams']}")
    print(f"Total de partidas: {summary['matches']}")
    print(f"Partidas com resultado: {len(results)}")
    print(f"Partidas futuras: {summary['future_fixtures']}")
    print(f"Partidas de hoje: {summary['today_fixtures']}")
    print(f"Partidas passadas sem placar: {summary['past_fixtures']}")
    print(f"Ultimo resultado: {results['date'].max()}")

    print("\nCOBERTURA DAS ESTATISTICAS")

    coverage = (
        results[STATS_COLUMNS]
        .notna()
        .mean()
        .mul(100)
    )

    for column, percentage in coverage.items():
        print(f"{column}: {percentage:.2f}%")

    print("\nFORNECEDORES INFORMADOS")

    print(
        results["source"]
        .value_counts()
        .to_string()
    )

    print(f"\nDiretorio: {DATA_DIR}")

    if summary["past_fixtures"]:
        print(
            "\nATENCAO: existem partidas passadas "
            "sem resultado."
        )

    print("\nColeta concluida com sucesso!")


if __name__ == "__main__":
    collect_open_matchday()
