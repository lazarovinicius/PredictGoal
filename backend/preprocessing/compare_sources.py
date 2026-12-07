import json

import pandas as pd

from backend.collectors.openfootball import (
    DATA_DIR,
    extract_score,
)

from backend.preprocessing.team_names import (
    normalize_team,
)


BASE_URL = (
    "https://raw.githubusercontent.com/"
    "oladeeayo/open-matchday/master/"
    "data/ENG_1_premier-league/"
)


def compare_sources():

    print("=" * 55)
    print("PREDICTGOAL - COMPARACAO DE FONTES")
    print("=" * 55)

    # Carrega OpenFootball
    file_path = DATA_DIR / "2026-27.json"

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    openfootball = {}

    for match in data["matches"]:

        key = (
            normalize_team(match["team1"]),
            normalize_team(match["team2"]),
        )

        if key in openfootball:
            raise ValueError(f"Partida duplicada: {key}")

        openfootball[key] = {
            "date": match["date"],
            "score": extract_score(match),
        }

    # Carrega Open Matchday
    results = pd.read_csv(
        BASE_URL + "results_2627.csv"
    )

    fixtures = pd.read_csv(
        BASE_URL + "fixtures_2627.csv"
    )

    matchday = {}

    for _, row in results.iterrows():

        key = (
            normalize_team(row["home"]),
            normalize_team(row["away"]),
        )

        if key in matchday:
            raise ValueError(f"Partida duplicada: {key}")

        matchday[key] = {
            "date": row["date"],
            "score": (
                int(row["ft_home"]),
                int(row["ft_away"]),
            ),
        }

    for _, row in fixtures.iterrows():

        key = (
            normalize_team(row["home"]),
            normalize_team(row["away"]),
        )

        if key in matchday:
            raise ValueError(f"Partida duplicada: {key}")

        matchday[key] = {
            "date": row["date"],
            "score": None,
        }

    # Compara partidas
    keys_of = set(openfootball)
    keys_md = set(matchday)

    common = keys_of & keys_md

    only_of = keys_of - keys_md
    only_md = keys_md - keys_of

    date_differences = []
    score_differences = []
    recovered_results = []
    missing_in_matchday = []
    matching_scores = 0

    for key in sorted(common):

        of = openfootball[key]
        md = matchday[key]

        if of["date"] != md["date"]:
            date_differences.append(
                (key, of["date"], md["date"])
            )

        if of["score"] is not None:

            if md["score"] is None:
                missing_in_matchday.append(key)

            elif of["score"] != md["score"]:
                score_differences.append(
                    (key, of["score"], md["score"])
                )

            else:
                matching_scores += 1

        elif md["score"] is not None:
            recovered_results.append(key)

    print(f"Partidas OpenFootball: {len(keys_of)}")
    print(f"Partidas Open Matchday: {len(keys_md)}")
    print(f"Partidas correspondentes: {len(common)}")
    print(f"Somente OpenFootball: {len(only_of)}")
    print(f"Somente Open Matchday: {len(only_md)}")
    print(f"Placares iguais: {matching_scores}")
    print(f"Divergencias de placar: {len(score_differences)}")
    print(f"Divergencias de data: {len(date_differences)}")
    print(f"Resultados recuperados: {len(recovered_results)}")
    print(f"Resultados ausentes no Matchday: {len(missing_in_matchday)}")

    print("\nExemplos de divergencias de data:")

    for item in date_differences[:10]:
        print(item)

    print("\nExemplos de divergencias de placar:")

    for item in score_differences[:10]:
        print(item)

    print("\nExemplos de resultados recuperados:")

    for item in recovered_results[:10]:
        print(item)

    print("\nComparacao concluida.")


if __name__ == "__main__":
    compare_sources()
