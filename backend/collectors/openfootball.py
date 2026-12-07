import json
from pathlib import Path

import requests
from dotenv import dotenv_values


# Diretório principal do projeto
BASE_DIR = Path(__file__).resolve().parents[2]

# Configurações do projeto
CONFIG = {
    **dotenv_values(BASE_DIR / ".env.example"),
    **dotenv_values(BASE_DIR / ".env"),
}

DATA_DIR = BASE_DIR / CONFIG.get(
    "DATA_RAW_DIR", "data/raw"
) / "premier_league"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "openfootball/football.json/master"
)

START_SEASON = int(CONFIG.get("START_SEASON", 2016))
CURRENT_SEASON = int(CONFIG.get("CURRENT_SEASON", 2026))


def extract_score(match):
    """Extrai o placar nos formatos conhecidos."""

    if not isinstance(match, dict):
        return None

    score = match.get("score")

    # Formato dicionário
    if isinstance(score, dict):
        score = score.get("ft")

    # Formato lista
    if (
        isinstance(score, list)
        and len(score) == 2
        and all(
            type(goal) is int and goal >= 0
            for goal in score
        )
    ):
        return score[0], score[1]

    return None


def download_season(year):
    """Baixa os dados de uma temporada da Premier League."""

    season = f"{year}-{str(year + 1)[-2:]}"
    url = f"{BASE_URL}/{season}/en.1.json"

    print(f"Baixando temporada {season}...")

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, dict):
        raise ValueError("Formato de arquivo inválido.")

    matches = data.get("matches")

    if not isinstance(matches, list) or not matches:
        raise ValueError("Nenhuma partida encontrada.")

    completed = 0
    pending = 0
    invalid = 0

    for match in matches:

        if extract_score(match) is not None:
            completed += 1

        elif (
            isinstance(match, dict)
            and match.get("score") in (None, {}, [])
        ):
            pending += 1

        else:
            invalid += 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    file_path = DATA_DIR / f"{season}.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"  Partidas cadastradas: {len(matches)}")
    print(f"  Partidas finalizadas: {completed}")
    print(f"  Partidas sem resultado: {pending}")
    print(f"  Placares invalidos: {invalid}")
    print(f"  Arquivo salvo: {file_path.name}")
    print()

    return len(matches), completed, pending, invalid


def collect_all_seasons():
    """Coleta todas as temporadas configuradas."""

    total_matches = 0
    total_completed = 0
    total_pending = 0
    total_invalid = 0
    failed_seasons = []

    print("=" * 50)
    print("PREDICTGOAL - COLETA DE DADOS")
    print("Campeonato: Premier League")
    print("Fonte: OpenFootball")
    print("=" * 50)
    print()

    for year in range(START_SEASON, CURRENT_SEASON + 1):

        try:
            matches, completed, pending, invalid = (
                download_season(year)
            )

            total_matches += matches
            total_completed += completed
            total_pending += pending
            total_invalid += invalid

        except (
            requests.RequestException,
            ValueError,
            OSError
        ) as error:

            failed_seasons.append(year)

            print(f"Erro na temporada {year}: {error}")
            print()

    print("=" * 50)
    print("RESUMO DA COLETA")
    print("=" * 50)
    print(f"Total de partidas: {total_matches}")
    print(f"Partidas finalizadas: {total_completed}")
    print(f"Partidas sem resultado: {total_pending}")
    print(f"Placares invalidos: {total_invalid}")
    print(f"Temporadas com falha: {failed_seasons}")

    if failed_seasons or total_invalid:
        print("Coleta concluida com pendencias.")
    else:
        print("Coleta concluida com sucesso!")


if __name__ == "__main__":
    collect_all_seasons()
