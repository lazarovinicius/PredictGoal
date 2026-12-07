import json

from collections import Counter
from datetime import date
from pathlib import Path

from backend.collectors.openfootball import (
    DATA_DIR,
    CONFIG,
    BASE_DIR,
    extract_score,
)

from backend.preprocessing.team_names import normalize_team


CORRECTED_DIR = (
    BASE_DIR
    / CONFIG.get("DATA_PROCESSED_DIR", "data/processed")
    / "premier_league"
    / "corrected"
)


def correct_match_date(season, match):
    """Corrige o erro conhecido da temporada 2019/20."""

    original_date = date.fromisoformat(match["date"])

    if (
        season == "2019-20"
        and original_date.year == 2019
        and original_date.month == 7
    ):
        round_number = int(match["round"].split()[-1])

        if not 32 <= round_number <= 38:
            raise ValueError(
                f"Rodada inesperada: {match}"
            )

        return original_date.replace(year=2020).isoformat()

    return original_date.isoformat()


def process_season(file_path):

    season = file_path.stem

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    matches = data["matches"]

    corrected_count = 0
    processed_matches = []
    match_keys = set()
    teams = set()

    for match in matches:

        processed_match = match.copy()

        original_date = match["date"]

        corrected_date = correct_match_date(
            season,
            match,
        )

        if original_date != corrected_date:
            corrected_count += 1

        processed_match["original_date"] = original_date
        processed_match["date"] = corrected_date

        processed_match["date_corrected"] = (
            original_date != corrected_date
        )

        processed_match["team1"] = normalize_team(
            match["team1"]
        )

        processed_match["team2"] = normalize_team(
            match["team2"]
        )

        home = processed_match["team1"]
        away = processed_match["team2"]

        if home == away:
            raise ValueError(
                f"Equipes iguais: {home}"
            )

        key = (home, away)

        if key in match_keys:
            raise ValueError(
                f"Partida duplicada: {key}"
            )

        match_keys.add(key)

        teams.add(home)
        teams.add(away)

        processed_matches.append(processed_match)

    if len(processed_matches) != 380:
        raise ValueError(
            f"Quantidade incorreta de partidas: {season}"
        )

    if len(teams) != 20:
        raise ValueError(
            f"Quantidade incorreta de equipes: {season}"
        )

    # Verifica jogos em casa e fora
    home_counts = Counter(
        m["team1"] for m in processed_matches
    )

    away_counts = Counter(
        m["team2"] for m in processed_matches
    )

    for team in teams:
        if home_counts[team] != 19:
            raise ValueError(
                f"Jogos em casa incorretos: {team}"
            )

        if away_counts[team] != 19:
            raise ValueError(
                f"Jogos fora incorretos: {team}"
            )

    processed_matches.sort(
        key=lambda m: (
            m["date"],
            m.get("time") or "",
            m["team1"],
            m["team2"],
        )
    )

    start_date = processed_matches[0]["date"]
    end_date = processed_matches[-1]["date"]

    if season == "2019-20":

        if corrected_count not in (0, 66):
            raise ValueError(
                "Quantidade inesperada de correcoes."
            )

        if start_date != "2019-08-09":
            raise ValueError(
                "Inicio incorreto da temporada 2019-20."
            )

        if end_date != "2020-07-26":
            raise ValueError(
                "Fim incorreto da temporada 2019-20."
            )

    data["matches"] = processed_matches

    CORRECTED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = CORRECTED_DIR / file_path.name

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    completed = sum(
        extract_score(m) is not None
        for m in processed_matches
    )

    print("-" * 55)
    print(f"Temporada: {season}")
    print(f"Partidas: {len(processed_matches)}")
    print(f"Equipes: {len(teams)}")
    print(f"Partidas com resultado: {completed}")
    print(f"Datas corrigidas: {corrected_count}")
    print(f"Inicio: {start_date}")
    print(f"Fim: {end_date}")
    print("Arquivo processado com sucesso.")

    return {
        "matches": len(processed_matches),
        "completed": completed,
        "corrected": corrected_count,
    }


def process_all_seasons():

    print("=" * 55)
    print("PREDICTGOAL - CORRECAO DOS DADOS")
    print("=" * 55)

    files = sorted(DATA_DIR.glob("*.json"))

    if not files:
        raise FileNotFoundError(
            "Nenhum arquivo historico encontrado."
        )

    totals = Counter()

    for file_path in files:
        totals.update(process_season(file_path))

    print("\n" + "=" * 55)
    print("RESUMO DO PROCESSAMENTO")
    print("=" * 55)

    print(f"Temporadas: {len(files)}")
    print(f"Total de partidas: {totals['matches']}")
    print(f"Partidas com resultado: {totals['completed']}")
    print(f"Total de datas corrigidas: {totals['corrected']}")
    print(f"Diretorio: {CORRECTED_DIR}")

    print("\nProcessamento concluido com sucesso!")


if __name__ == "__main__":
    process_all_seasons()
