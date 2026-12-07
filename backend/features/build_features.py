import argparse
import math
import time

import pandas as pd

from backend.collectors.openfootball import (
    BASE_DIR,
    CONFIG,
)

from backend.features.team_form import (
    calculate_recent_form,
)

from backend.features.home_away import (
    calculate_match_venue_features,
)

from backend.features.head_to_head import (
    calculate_h2h_features,
)

from backend.features.standings import (
    calculate_standings,
    get_team_standings,
)

from backend.features.elo_rating import (
    INITIAL_ELO,
    HOME_ADVANTAGE,
    expected_score,
    update_ratings,
)


DATA_DIR = (
    BASE_DIR
    / CONFIG.get(
        "DATA_PROCESSED_DIR",
        "data/processed",
    )
    / "premier_league"
)

INPUT_FILE = DATA_DIR / "historical_matches.csv"

OUTPUT_FILE = DATA_DIR / "ml_dataset.csv"

METADATA_COLUMNS = [
    "match_id",
    "season",
    "date",
    "round",
    "home_team",
    "away_team",
    "target",
]

EXPECTED_FEATURES = 245


def load_matches():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Arquivo nao encontrado: {INPUT_FILE}"
        )

    matches = pd.read_csv(INPUT_FILE)

    matches["date"] = pd.to_datetime(
        matches["date"],
        errors="raise",
    )

    matches = matches.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

    if matches["match_id"].duplicated().any():
        raise ValueError(
            "Partidas duplicadas na base."
        )

    if not matches["status"].eq("finished").all():
        raise ValueError(
            "Existem partidas nao finalizadas."
        )

    if not matches["target"].isin([0, 1, 2]).all():
        raise ValueError(
            "Variavel alvo invalida."
        )

    return matches


def safe_difference(first, second):

    if pd.isna(first) or pd.isna(second):
        return None

    return first - second


def build_comparative_features(
    home_form,
    away_form,
):

    features = {}

    metrics = [
        "points_per_game",
        "avg_goals_scored",
        "avg_goals_conceded",
        "win_rate",
        "clean_sheet_rate",
        "scoring_rate",
    ]

    for window in (5, 10):

        for metric in metrics:

            key = f"last_{window}_{metric}"

            features[
                f"diff_last_{window}_{metric}"
            ] = safe_difference(
                home_form[key],
                away_form[key],
            )

    return features


def build_standings_features(
    table,
    home_team,
    away_team,
):

    home = get_team_standings(
        table,
        home_team,
    )

    away = get_team_standings(
        table,
        away_team,
    )

    features = {}

    for name, value in home.items():

        features[
            f"home_standings_{name}"
        ] = value

    for name, value in away.items():

        features[
            f"away_standings_{name}"
        ] = value

    features["standings_position_advantage"] = (
        away["position"] - home["position"]
    )

    features["standings_points_difference"] = (
        home["points"] - away["points"]
    )

    features["standings_goal_difference_gap"] = (
        home["goal_difference"]
        - away["goal_difference"]
    )

    features["standings_ppg_difference"] = (
        safe_difference(
            home["points_per_game"],
            away["points_per_game"],
        )
    )

    return features


def build_elo_features(
    ratings,
    home_team,
    away_team,
):

    home_rating = ratings.get(
        home_team,
        INITIAL_ELO,
    )

    away_rating = ratings.get(
        away_team,
        INITIAL_ELO,
    )

    home_expected = expected_score(
        home_rating,
        away_rating,
    )

    return {
        "home_elo": home_rating,

        "away_elo": away_rating,

        "elo_difference": (
            home_rating - away_rating
        ),

        "elo_adjusted_difference": (
            home_rating
            + HOME_ADVANTAGE
            - away_rating
        ),

        "home_elo_expected_score": (
            home_expected
        ),

        "away_elo_expected_score": (
            1 - home_expected
        ),

        "home_elo_has_history": int(
            home_team in ratings
        ),

        "away_elo_has_history": int(
            away_team in ratings
        ),
    }


def build_match_features(
    history,
    match,
    standings_table,
    ratings,
):

    home_team = match.home_team
    away_team = match.away_team
    before_date = match.date

    home_form = calculate_recent_form(
        history,
        home_team,
        before_date,
    )

    away_form = calculate_recent_form(
        history,
        away_team,
        before_date,
    )

    features = {}

    for name, value in home_form.items():

        features[f"home_{name}"] = value

    for name, value in away_form.items():

        features[f"away_{name}"] = value

    features.update(
        calculate_match_venue_features(
            history,
            home_team,
            away_team,
            before_date,
        )
    )

    features.update(
        calculate_h2h_features(
            history,
            home_team,
            away_team,
            before_date,
        )
    )

    features.update(
        build_standings_features(
            standings_table,
            home_team,
            away_team,
        )
    )

    features.update(
        build_elo_features(
            ratings,
            home_team,
            away_team,
        )
    )

    features.update(
        build_comparative_features(
            home_form,
            away_form,
        )
    )

    if len(features) != EXPECTED_FEATURES:

        raise ValueError(
            "Quantidade inesperada de "
            f"caracteristicas: {len(features)}"
        )

    record = {
        "match_id": match.match_id,
        "season": match.season,
        "date": match.date,
        "round": match.round,
        "home_team": home_team,
        "away_team": away_team,
        "target": match.target,
    }

    record.update(features)

    return record


def update_daily_ratings(
    ratings,
    daily_matches,
):

    for match in daily_matches.itertuples(
        index=False
    ):

        home_rating = ratings.get(
            match.home_team,
            INITIAL_ELO,
        )

        away_rating = ratings.get(
            match.away_team,
            INITIAL_ELO,
        )

        new_home, new_away = update_ratings(
            home_rating,
            away_rating,
            match.home_goals,
            match.away_goals,
        )

        ratings[match.home_team] = new_home
        ratings[match.away_team] = new_away


def build_dataset(limit=None):

    start_time = time.perf_counter()

    matches = load_matches()

    if limit is not None and limit <= 0:
        raise ValueError(
            "O limite deve ser positivo."
        )

    selected = (
        matches
        if limit is None
        else matches.head(limit)
    )

    total = len(selected)

    records = []

    ratings = {}

    processed = 0

    print("=" * 60)
    print("PREDICTGOAL - ENGENHARIA DE CARACTERISTICAS")
    print("=" * 60)

    print(f"\nPartidas selecionadas: {total}")
    print(
        f"Caracteristicas por partida: "
        f"{EXPECTED_FEATURES}"
    )

    for current_date, daily_matches in (
        selected.groupby("date", sort=True)
    ):

        # Somente resultados anteriores ao dia.
        history = matches.loc[
            matches["date"] < current_date
        ]

        # A tabela e calculada uma vez por
        # temporada e data.
        standings_cache = {}

        for season in daily_matches["season"].unique():

            standings_cache[season] = (
                calculate_standings(
                    matches,
                    season,
                    current_date,
                )
            )

        # Todas as partidas do dia recebem
        # caracteristicas antes das atualizacoes Elo.
        for match in daily_matches.itertuples(
            index=False
        ):

            record = build_match_features(
                history,
                match,
                standings_cache[match.season],
                ratings,
            )

            records.append(record)

            processed += 1

            if processed % 100 == 0 or processed == total:

                percentage = processed / total * 100

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                print(
                    f"Processadas: {processed}/{total}"
                    f" ({percentage:.2f}%)"
                    f" | Tempo: {elapsed:.1f}s",
                    flush=True,
                )

        # Os resultados do dia so entram no Elo
        # depois de gerar todas as caracteristicas.
        update_daily_ratings(
            ratings,
            daily_matches,
        )

    dataset = pd.DataFrame(records)

    if len(dataset) != total:
        raise ValueError(
            "Quantidade incorreta de registros."
        )

    if dataset["match_id"].duplicated().any():
        raise ValueError(
            "Partidas duplicadas na base final."
        )

    feature_columns = [
        column
        for column in dataset.columns
        if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) != EXPECTED_FEATURES:
        raise ValueError(
            "Quantidade incorreta de colunas."
        )

    for column in feature_columns:

        dataset[column] = pd.to_numeric(
            dataset[column],
            errors="raise",
        )

    infinite_values = dataset[
        feature_columns
    ].isin(
        [math.inf, -math.inf]
    ).sum().sum()

    if infinite_values:
        raise ValueError(
            "Valores infinitos encontrados."
        )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_FILE
        if limit is None
        else DATA_DIR / "ml_dataset_sample.csv"
    )

    dataset.to_csv(
        output_file,
        index=False,
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)
    print("RESUMO DO PROCESSAMENTO")
    print("=" * 60)

    print(f"Partidas: {len(dataset)}")
    print(
        f"Caracteristicas: {len(feature_columns)}"
    )
    print(
        f"Total de colunas: {len(dataset.columns)}"
    )
    print(
        f"Duplicidades: "
        f"{dataset['match_id'].duplicated().sum()}"
    )
    print(
        f"Valores infinitos: {infinite_values}"
    )
    print(
        f"Valores ausentes nas caracteristicas: "
        f"{dataset[feature_columns].isna().sum().sum()}"
    )

    print("\nDistribuicao da variavel alvo:")

    print(
        dataset["target"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(f"\nTempo total: {elapsed:.2f}s")
    print(f"Arquivo gerado: {output_file}")

    print("\nProcessamento concluido com sucesso!")

    return dataset


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Gera a base de caracteristicas "
            "do PredictGoal."
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita a quantidade de partidas.",
    )

    args = parser.parse_args()

    build_dataset(limit=args.limit)
