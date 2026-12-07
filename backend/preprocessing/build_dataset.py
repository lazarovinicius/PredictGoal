import json

import pandas as pd

from backend.collectors.openfootball import (
    BASE_DIR,
    CONFIG,
    extract_score,
)

from backend.preprocessing.correct_data import (
    CORRECTED_DIR,
)


OUTPUT_DIR = (
    BASE_DIR
    / CONFIG.get("DATA_PROCESSED_DIR", "data/processed")
    / "premier_league"
)

CURRENT_SEASON = int(
    CONFIG.get("CURRENT_SEASON", 2026)
)

START_SEASON = int(
    CONFIG.get("START_SEASON", 2016)
)


def get_result(home_goals, away_goals):
    """Classifica o resultado da partida."""

    if home_goals > away_goals:
        return "H"

    if home_goals < away_goals:
        return "A"

    return "D"


def get_target(result):
    """Converte o resultado em classe numerica."""

    classes = {
        "A": 0,
        "D": 1,
        "H": 2,
    }

    return classes[result]


def create_match_id(season, home, away):
    """Cria um identificador unico para a partida."""

    home_key = home.lower().replace(" ", "_")
    away_key = away.lower().replace(" ", "_")

    return f"{season}_{home_key}_{away_key}"


def build_historical_dataset():

    print("=" * 55)
    print("PREDICTGOAL - CONSTRUCAO DA BASE HISTORICA")
    print("=" * 55)

    records = []

    for year in range(START_SEASON, CURRENT_SEASON):

        season = f"{year}-{(year + 1) % 100:02d}"

        file_path = CORRECTED_DIR / f"{season}.json"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Temporada nao encontrada: {season}"
            )

        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        season_records = []

        for match in data["matches"]:

            score = extract_score(match)

            if score is None:
                raise ValueError(
                    f"Partida historica sem resultado: {match}"
                )

            home_goals, away_goals = score

            home = match["team1"]
            away = match["team2"]

            result = get_result(
                home_goals,
                away_goals,
            )

            record = {
                "match_id": create_match_id(
                    season,
                    home,
                    away,
                ),
                "season": season,
                "date": match["date"],
                "original_date": match.get(
                    "original_date",
                    match["date"],
                ),
                "date_corrected": match.get(
                    "date_corrected",
                    False,
                ),
                "round": int(
                    match["round"].split()[-1]
                ),
                "home_team": home,
                "away_team": away,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "total_goals": home_goals + away_goals,
                "result": result,
                "target": get_target(result),
                "status": "finished",
                "source": "openfootball",
            }

            season_records.append(record)

        if len(season_records) != 380:
            raise ValueError(
                f"Temporada incompleta: {season}"
            )

        records.extend(season_records)

        print(
            f"{season}: "
            f"{len(season_records)} partidas adicionadas."
        )

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("Base historica vazia.")

    df["date"] = pd.to_datetime(
        df["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    df = df.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if df["match_id"].duplicated().any():
        raise ValueError(
            "Identificadores duplicados."
        )

    if df.isna().any().any():
        raise ValueError(
            "Valores ausentes na base historica."
        )

    expected_matches = (
        CURRENT_SEASON - START_SEASON
    ) * 380

    if len(df) != expected_matches:
        raise ValueError(
            "Quantidade total de partidas incorreta."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "historical_matches.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )

    print("\n" + "=" * 55)
    print("RESUMO DA BASE HISTORICA")
    print("=" * 55)

    print(f"Temporadas: {df['season'].nunique()}")
    print(f"Partidas: {len(df)}")
    print(f"Colunas: {len(df.columns)}")

    teams = (
        set(df["home_team"])
        | set(df["away_team"])
    )

    print(f"Equipes distintas: {len(teams)}")
    print(f"Primeira partida: {df['date'].min().date()}")
    print(f"Ultima partida: {df['date'].max().date()}")
    print(f"Duplicidades: {df['match_id'].duplicated().sum()}")
    print(f"Valores ausentes: {df.isna().sum().sum()}")

    print("\nDISTRIBUICAO DOS RESULTADOS")

    labels = {
        "H": "Vitoria do mandante",
        "D": "Empate",
        "A": "Vitoria do visitante",
    }

    for result, label in labels.items():

        count = int(
            (df["result"] == result).sum()
        )

        percentage = count / len(df) * 100

        print(
            f"{label}: {count} "
            f"({percentage:.2f}%)"
        )

    print("\nPRIMEIRAS CINCO PARTIDAS")

    columns = [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "result",
        "target",
    ]

    print(
        df[columns].head().to_string(index=False)
    )

    print(f"\nArquivo gerado: {output_path}")

    print("\nBase historica criada com sucesso!")


if __name__ == "__main__":
    build_historical_dataset()
