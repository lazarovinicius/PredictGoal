import numpy as np
import pandas as pd

from backend.features.build_features import (
    INPUT_FILE,
    OUTPUT_FILE,
    METADATA_COLUMNS,
    EXPECTED_FEATURES,
)


def validate_dataset():

    original = pd.read_csv(INPUT_FILE)
    dataset = pd.read_csv(OUTPUT_FILE)

    errors = []

    def check(description, condition):

        passed = bool(condition)

        status = "OK" if passed else "ERRO"

        print(f"[{status}] {description}")

        if not passed:
            errors.append(description)

    print("=" * 65)
    print("PREDICTGOAL - VALIDACAO DA BASE DE MACHINE LEARNING")
    print("=" * 65)

    print("\n1. VALIDACAO ESTRUTURAL\n")

    features = [
        column
        for column in dataset.columns
        if column not in METADATA_COLUMNS
    ]

    check(
        "Quantidade correta de partidas",
        len(dataset) == len(original) == 3800,
    )

    check(
        "Quantidade correta de caracteristicas",
        len(features) == EXPECTED_FEATURES,
    )

    check(
        "Quantidade correta de colunas",
        len(dataset.columns) == 252,
    )

    check(
        "Dez temporadas historicas",
        dataset["season"].nunique() == 10,
    )

    check(
        "380 partidas por temporada",
        dataset["season"]
        .value_counts()
        .eq(380)
        .all(),
    )

    check(
        "Nenhuma partida duplicada",
        not dataset["match_id"].duplicated().any(),
    )

    check(
        "Nenhum metadado ausente",
        not dataset[METADATA_COLUMNS]
        .isna()
        .any()
        .any(),
    )

    check(
        "Todas as caracteristicas numericas",
        len(
            dataset[features].select_dtypes(
                include="number"
            ).columns
        ) == EXPECTED_FEATURES,
    )

    check(
        "Nenhum valor infinito",
        not np.isinf(
            dataset[features].to_numpy(dtype=float)
        ).any(),
    )

    dates = pd.to_datetime(
        dataset["date"],
        errors="raise",
    )

    check(
        "Ordem cronologica correta",
        dates.is_monotonic_increasing,
    )

    check(
        "Equipes diferentes em todas as partidas",
        dataset["home_team"]
        .ne(dataset["away_team"])
        .all(),
    )

    print("\n2. VALIDACAO DA VARIAVEL ALVO\n")

    check(
        "Classes validas",
        set(dataset["target"].unique())
        == {0, 1, 2},
    )

    expected_target = np.select(
        [
            original["home_goals"]
            > original["away_goals"],

            original["home_goals"]
            == original["away_goals"],
        ],
        [2, 1],
        default=0,
    )

    check(
        "Target original corresponde aos placares",
        np.array_equal(
            original["target"].to_numpy(),
            expected_target,
        ),
    )

    merged = original[
        METADATA_COLUMNS
    ].merge(
        dataset[METADATA_COLUMNS],
        on="match_id",
        suffixes=("_original", "_ml"),
        validate="one_to_one",
    )

    check(
        "Correspondencia entre as bases",
        len(merged) == len(original) == len(dataset),
    )

    for column in METADATA_COLUMNS:

        if column == "match_id":
            continue

        check(
            f"Correspondencia do campo {column}",
            merged[f"{column}_original"]
            .eq(merged[f"{column}_ml"])
            .all(),
        )

    print("\n3. VALIDACAO DAS CARACTERISTICAS\n")

    forbidden = [
        "home_goals",
        "away_goals",
        "total_goals",
        "result",
        "status",
        "source",
        "original_date",
        "date_corrected",
    ]

    check(
        "Nenhuma coluna proibida",
        not any(
            column in dataset.columns
            for column in forbidden
        ),
    )

    rate_columns = [
        column
        for column in features
        if (
            column.endswith("_rate")
            or column.endswith("_percentage")
        )
        and not column.startswith("diff_")
    ]

    valid_rates = all(
        dataset[column]
        .dropna()
        .between(0, 1)
        .all()
        for column in rate_columns
    )

    check(
        "Taxas e aproveitamentos entre 0 e 1",
        valid_rates,
    )

    ppg_columns = [
        column
        for column in features
        if column.endswith("_points_per_game")
        and not column.startswith("diff_")
    ]

    check(
        "Pontos por jogo entre 0 e 3",
        all(
            dataset[column]
            .dropna()
            .between(0, 3)
            .all()
            for column in ppg_columns
        ),
    )

    print("\n4. VALIDACAO DO DESEMPENHO RECENTE\n")

    for side in ("home", "away"):

        for window in (5, 10):

            prefix = f"{side}_last_{window}_"

            games = dataset[prefix + "games"]
            wins = dataset[prefix + "wins"]
            draws = dataset[prefix + "draws"]
            losses = dataset[prefix + "losses"]
            points = dataset[prefix + "points"]

            check(
                f"{prefix}limite de partidas",
                games.between(0, window).all(),
            )

            check(
                f"{prefix}resultados consistentes",
                games.eq(
                    wins + draws + losses
                ).all(),
            )

            check(
                f"{prefix}pontuacao consistente",
                points.eq(
                    wins * 3 + draws
                ).all(),
            )

            check(
                f"{prefix}saldo consistente",
                dataset[prefix + "goal_difference"]
                .eq(
                    dataset[prefix + "goals_scored"]
                    - dataset[prefix + "goals_conceded"]
                ).all(),
            )

    print("\n5. VALIDACAO DOS CONFRONTOS DIRETOS\n")

    h2h_windows = [
        ("h2h_last_5_", 5),
        ("h2h_last_10_", 10),
        ("h2h_same_venue_last_5_", 5),
    ]

    for prefix, window in h2h_windows:

        games = dataset[prefix + "games"]

        check(
            f"{prefix}limite de partidas",
            games.between(0, window).all(),
        )

        check(
            f"{prefix}resultados consistentes",
            games.eq(
                dataset[prefix + "home_wins"]
                + dataset[prefix + "away_wins"]
                + dataset[prefix + "draws"]
            ).all(),
        )

        check(
            f"{prefix}ambas marcam consistente",
            dataset[prefix + "both_teams_scored"]
            .between(0, games)
            .all(),
        )

        check(
            f"{prefix}over 2.5 consistente",
            dataset[prefix + "over_2_5"]
            .between(0, games)
            .all(),
        )

    print("\n6. VALIDACAO DA CLASSIFICACAO\n")

    for side in ("home", "away"):

        prefix = f"{side}_standings_"

        games = dataset[prefix + "games"]
        wins = dataset[prefix + "wins"]
        draws = dataset[prefix + "draws"]
        losses = dataset[prefix + "losses"]

        check(
            f"{side}: posicao entre 1 e 20",
            dataset[prefix + "position"]
            .between(1, 20)
            .all(),
        )

        check(
            f"{side}: maximo de 37 jogos anteriores",
            games.between(0, 37).all(),
        )

        check(
            f"{side}: resultados consistentes",
            games.eq(
                wins + draws + losses
            ).all(),
        )

        check(
            f"{side}: pontuacao consistente",
            dataset[prefix + "points"]
            .eq(wins * 3 + draws)
            .all(),
        )

    print("\n7. VALIDACAO DO SISTEMA ELO\n")

    check(
        "Ratings Elo preenchidos",
        dataset[["home_elo", "away_elo"]]
        .notna()
        .all()
        .all(),
    )

    check(
        "Diferenca Elo consistente",
        np.allclose(
            dataset["elo_difference"],
            dataset["home_elo"]
            - dataset["away_elo"],
        ),
    )

    check(
        "Vantagem do mandante consistente",
        np.allclose(
            dataset["elo_adjusted_difference"],
            dataset["elo_difference"] + 60,
        ),
    )

    check(
        "Pontuacoes esperadas somam 1",
        np.allclose(
            dataset["home_elo_expected_score"]
            + dataset["away_elo_expected_score"],
            1,
        ),
    )

    check(
        "Pontuacoes esperadas entre 0 e 1",
        dataset["home_elo_expected_score"]
        .between(0, 1)
        .all()
        and dataset["away_elo_expected_score"]
        .between(0, 1)
        .all(),
    )

    expected_elo = 1 / (
        1 + 10 ** (
            -dataset["elo_adjusted_difference"] / 400
        )
    )

    check(
        "Formula Elo consistente",
        np.allclose(
            dataset["home_elo_expected_score"],
            expected_elo,
        ),
    )

    print("\n8. VALIDACAO DOS VALORES AUSENTES\n")

    train = dataset.loc[
        dataset["season"] <= "2022-23"
    ]

    check(
        "Nenhuma caracteristica totalmente ausente no treino",
        not train[features].isna().all().any(),
    )

    missing = dataset[features].isna().sum().sum()

    percentage = (
        missing / dataset[features].size * 100
    )

    print(f"Valores ausentes: {missing}")
    print(f"Percentual: {percentage:.2f}%")

    print("\n" + "=" * 65)
    print("RESULTADO FINAL")
    print("=" * 65)

    print(f"Total de erros: {len(errors)}")

    if errors:

        for error in errors:
            print(f"- {error}")

        raise SystemExit(1)

    print("\nBASE APROVADA NAS VALIDACOES ESTRUTURAIS!")


if __name__ == "__main__":
    validate_dataset()
