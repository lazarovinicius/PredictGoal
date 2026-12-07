import json
from collections import Counter
from datetime import date
from pathlib import Path

from backend.collectors.openfootball import (
    DATA_DIR,
    extract_score,
)


def validate_season(file_path):
    """Valida os dados de uma temporada."""

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    matches = data["matches"]

    teams = set()
    match_keys = Counter()

    completed = 0
    future_matches = 0
    past_without_score = 0
    today_without_score = 0
    future_with_score = 0
    invalid_dates = 0
    invalid_teams = 0
    invalid_scores = 0

    completed_dates = []

    today = date.today()

    for match in matches:

        if not isinstance(match, dict):
            invalid_teams += 1
            continue

        home = match.get("team1")
        away = match.get("team2")

        if (
            not isinstance(home, str)
            or not isinstance(away, str)
            or not home.strip()
            or not away.strip()
            or home.strip() == away.strip()
        ):
            invalid_teams += 1
            continue

        home = home.strip()
        away = away.strip()

        teams.add(home)
        teams.add(away)

        try:
            match_date = date.fromisoformat(
                match.get("date", "")
            )

        except (ValueError, TypeError):
            invalid_dates += 1
            continue

        # Cada mandante enfrenta cada visitante
        # uma vez por temporada.
        match_keys[(home, away)] += 1

        score = extract_score(match)

        if score is not None:

            if match_date > today:
                future_with_score += 1
            else:
                completed += 1
                completed_dates.append(match_date)

        elif match.get("score") not in (None, {}, []):
            invalid_scores += 1

        elif match_date < today:
            past_without_score += 1

        elif match_date == today:
            today_without_score += 1

        else:
            future_matches += 1

    duplicates = sum(
        count - 1
        for count in match_keys.values()
        if count > 1
    )

    last_result = (
        max(completed_dates)
        if completed_dates
        else "Nenhum"
    )

    print("-" * 55)
    print(f"Temporada: {file_path.stem}")
    print(f"Total de partidas: {len(matches)}")
    print(f"Equipes identificadas: {len(teams)}")
    print(f"Partidas com resultado: {completed}")
    print(f"Partidas futuras sem placar: {future_matches}")
    print(f"Partidas de hoje sem placar: {today_without_score}")
    print(f"Partidas passadas sem placar: {past_without_score}")
    print(f"Partidas futuras com placar: {future_with_score}")
    print(f"Partidas duplicadas: {duplicates}")
    print(f"Datas invalidas: {invalid_dates}")
    print(f"Equipes invalidas: {invalid_teams}")
    print(f"Placares invalidos: {invalid_scores}")
    print(f"Ultimo resultado disponivel: {last_result}")

    return {
        "matches": len(matches),
        "completed": completed,
        "future": future_matches,
        "today": today_without_score,
        "outdated": past_without_score,
        "future_with_score": future_with_score,
        "duplicates": duplicates,
        "invalid_dates": invalid_dates,
        "invalid_teams": invalid_teams,
        "invalid_scores": invalid_scores,
        "unexpected_team_count": int(len(teams) != 20),
        "unexpected_match_count": int(len(matches) != 380),
    }


def validate_all_seasons():
    """Valida todas as temporadas baixadas."""

    files = sorted(DATA_DIR.glob("*.json"))

    if not files:
        print("Nenhum arquivo encontrado.")
        return

    totals = Counter()

    print("=" * 55)
    print("PREDICTGOAL - VALIDACAO DOS DADOS")
    print("=" * 55)

    for file_path in files:
        result = validate_season(file_path)
        totals.update(result)

    print()
    print("=" * 55)
    print("RESUMO GERAL DA VALIDACAO")
    print("=" * 55)

    print(f"Temporadas: {len(files)}")
    print(f"Total de partidas: {totals['matches']}")
    print(f"Partidas com resultado: {totals['completed']}")
    print(f"Partidas futuras: {totals['future']}")
    print(f"Partidas de hoje sem placar: {totals['today']}")
    print(f"Partidas passadas sem placar: {totals['outdated']}")
    print(f"Partidas futuras com placar: {totals['future_with_score']}")
    print(f"Duplicidades: {totals['duplicates']}")
    print(f"Datas invalidas: {totals['invalid_dates']}")
    print(f"Equipes invalidas: {totals['invalid_teams']}")
    print(f"Placares invalidos: {totals['invalid_scores']}")
    print(f"Temporadas com quantidade inesperada de equipes: {totals['unexpected_team_count']}")
    print(f"Temporadas com quantidade inesperada de jogos: {totals['unexpected_match_count']}")

    errors = (
        totals["duplicates"]
        + totals["invalid_dates"]
        + totals["invalid_teams"]
        + totals["invalid_scores"]
        + totals["future_with_score"]
        + totals["unexpected_team_count"]
        + totals["unexpected_match_count"]
    )

    if errors:
        print("\nATENCAO: problemas encontrados nos dados.")

    elif totals["outdated"]:
        print("\nEstrutura valida, mas existem resultados desatualizados.")

    else:
        print("\nValidacao concluida com sucesso!")


if __name__ == "__main__":
    validate_all_seasons()
