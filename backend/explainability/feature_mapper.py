import re

from collections import Counter

from backend.explainability.model_loader import (
    get_original_feature_names,
    get_transformed_feature_names,
)

from backend.explainability.operational_model_loader import (
    get_operational_original_feature_names,
    get_operational_transformed_feature_names,
)

MISSING_PREFIX = "missingindicator_"


CATEGORY_NAMES = {
    "recent_form": "Forma recente",
    "venue_form": "Desempenho em casa e fora",
    "head_to_head": "Confrontos diretos",
    "standings": "Classificação",
    "elo": "Sistema Elo",
    "differences": "Diferenças estatísticas",
}


TEAM_NAMES = {
    "home": "mandante",
    "away": "visitante",
}


STAT_NAMES = {
    "games": "Partidas disputadas",
    "wins": "Vitórias",
    "draws": "Empates",
    "losses": "Derrotas",
    "goals_scored": "Gols marcados",
    "goals_conceded": "Gols sofridos",
    "goal_difference": "Saldo de gols",
    "avg_goals_scored": "Média de gols marcados",
    "avg_goals_conceded": "Média de gols sofridos",
    "points": "Pontos conquistados",
    "points_per_game": "Média de pontos por jogo",
    "win_rate": "Taxa de vitórias",
    "draw_rate": "Taxa de empates",
    "loss_rate": "Taxa de derrotas",
    "points_percentage": "Aproveitamento de pontos",
    "clean_sheets": "Jogos sem sofrer gols",
    "games_scored": "Jogos em que marcou gols",
    "games_without_scoring": "Jogos sem marcar gols",
    "clean_sheet_rate": "Taxa de jogos sem sofrer gols",
    "scoring_rate": "Taxa de jogos em que marcou gols",
    "days_since_last_match": "Dias desde o último jogo",
    "position": "Posição na classificação",
}


H2H_STAT_NAMES = {
    "games": "Confrontos disputados",
    "home_wins": "Vitórias do atual mandante",
    "away_wins": "Vitórias do atual visitante",
    "draws": "Empates",
    "home_goals": "Gols do atual mandante",
    "away_goals": "Gols do atual visitante",
    "home_avg_goals": "Média de gols do atual mandante",
    "away_avg_goals": "Média de gols do atual visitante",
    "home_win_rate": "Taxa de vitórias do atual mandante",
    "away_win_rate": "Taxa de vitórias do atual visitante",
    "draw_rate": "Taxa de empates",
    "home_points": "Pontos do atual mandante",
    "away_points": "Pontos do atual visitante",
    "home_points_percentage": "Aproveitamento do atual mandante",
    "away_points_percentage": "Aproveitamento do atual visitante",
    "home_clean_sheets": "Jogos sem sofrer gols do atual mandante",
    "away_clean_sheets": "Jogos sem sofrer gols do atual visitante",
    "avg_total_goals": "Média de gols totais",
    "both_teams_scored": "Jogos em que ambos marcaram",
    "both_teams_scored_rate": "Taxa de ambos marcarem",
    "over_2_5": "Jogos com mais de 2,5 gols",
    "over_2_5_rate": "Taxa de jogos com mais de 2,5 gols",
    "days_since_last_meeting": "Dias desde o último confronto",
}


ELO_NAMES = {
    "home_elo": "Força Elo do mandante",
    "away_elo": "Força Elo do visitante",
    "elo_difference": "Diferença de força Elo",
    "elo_adjusted_difference": "Diferença Elo ajustada pelo mando",
    "home_elo_expected_score": "Pontuação esperada Elo do mandante",
    "away_elo_expected_score": "Pontuação esperada Elo do visitante",
    "home_elo_has_history": "Disponibilidade de histórico Elo do mandante",
    "away_elo_has_history": "Disponibilidade de histórico Elo do visitante",
}


STANDINGS_DIFFERENCE_NAMES = {
    "standings_position_advantage": "Vantagem na classificação",
    "standings_points_difference": "Diferença de pontos na classificação",
    "standings_goal_difference_gap": "Diferença de saldo de gols",
    "standings_ppg_difference": "Diferença de média de pontos por jogo",
}


EXPECTED_CATEGORY_COUNTS = {
    "recent_form": 124,
    "venue_form": 62,
    "head_to_head": 102,
    "standings": 39,
    "elo": 8,
    "differences": 24,
}

def describe_original_feature(name):

    if name in ELO_NAMES:

        return "elo", ELO_NAMES[name]

    if name in STANDINGS_DIFFERENCE_NAMES:

        return (
            "standings",
            STANDINGS_DIFFERENCE_NAMES[name],
        )

    match = re.fullmatch(
        r"(home|away)_venue_last_(5)_(.+)",
        name,
    )

    if match:

        team, window, stat = match.groups()

        venue = (
            "em casa" if team == "home"
            else "fora de casa"
        )

        label = (
            f"{STAT_NAMES[stat]} do "
            f"{TEAM_NAMES[team]} "
            f"nos últimos {window} jogos "
            f"{venue}"
        )

        if stat == "days_since_last_match":

            label = (
                f"Dias desde o último jogo "
                f"{venue} do {TEAM_NAMES[team]}"
            )

        return "venue_form", label

    match = re.fullmatch(
        r"(home|away)_last_(5|10)_(.+)",
        name,
    )

    if match:

        team, window, stat = match.groups()

        label = (
            f"{STAT_NAMES[stat]} do "
            f"{TEAM_NAMES[team]} "
            f"nos últimos {window} jogos"
        )

        if stat == "days_since_last_match":

            label = (
                f"Dias desde o último jogo "
                f"do {TEAM_NAMES[team]} "
                f"(janela de {window} jogos)"
            )

        return "recent_form", label

    match = re.fullmatch(
        r"h2h_(same_venue_)?last_(5|10)_(.+)",
        name,
    )

    if match:

        same_venue, window, stat = (
            match.groups()
        )

        label = (
            f"{H2H_STAT_NAMES[stat]} "
            f"nos últimos {window} "
            f"confrontos diretos"
        )

        if same_venue:

            label += " com o mesmo mando de campo"

        return "head_to_head", label

    match = re.fullmatch(
        r"(home|away)_standings_(.+)",
        name,
    )

    if match:

        team, stat = match.groups()

        label = (
            f"{STAT_NAMES[stat]} do "
            f"{TEAM_NAMES[team]} "
            f"na temporada"
        )

        return "standings", label

    match = re.fullmatch(
        r"diff_last_(5|10)_(.+)",
        name,
    )

    if match:

        window, stat = match.groups()

        label = (
            f"Diferença entre mandante e visitante: "
            f"{STAT_NAMES[stat].lower()} "
            f"nos últimos {window} jogos"
        )

        return "differences", label

    raise ValueError(
        f"Feature desconhecida: {name}"
    )


def map_feature(name):

    is_missing_indicator = name.startswith(
        MISSING_PREFIX
    )

    original_name = name.removeprefix(
        MISSING_PREFIX
    )

    category, label = describe_original_feature(
        original_name
    )

    if is_missing_indicator:

        label = (
            f"Indicador de ausência: {label}"
        )

    return {
        "feature_name": name,
        "original_name": original_name,
        "label": label,
        "category": category,
        "category_label": CATEGORY_NAMES[category],
        "is_missing_indicator": is_missing_indicator,
    }

def get_mapping_feature_names(
    model_type="scientific",
):

    if model_type == "scientific":

        return (
            get_original_feature_names(),
            get_transformed_feature_names(),
        )

    if model_type == "operational":

        return (
            get_operational_original_feature_names(),
            get_operational_transformed_feature_names(),
        )

    raise ValueError(
        f"Tipo de modelo invalido: {model_type}"
    )


def build_feature_mapping(
    model_type="scientific",
):

    original_names, transformed_names = (
        get_mapping_feature_names(model_type)
    )

    if len(original_names) != 245:

        raise ValueError(
            "Quantidade original invalida."
        )

    if len(transformed_names) != 359:

        raise ValueError(
            "Quantidade transformada invalida."
        )

    if len(set(transformed_names)) != 359:

        raise ValueError(
            "Features transformadas duplicadas."
        )

    mapping = {}

    for name in transformed_names:

        information = map_feature(name)

        if information["original_name"] not in (
            original_names
        ):

            raise ValueError(
                f"Feature original inexistente: {name}"
            )

        mapping[name] = information

    validate_feature_mapping(
    mapping,
    model_type=model_type,
)

    return mapping


def validate_feature_mapping(
    mapping,
    model_type="scientific",
):

    original_names, transformed_names = (
        get_mapping_feature_names(model_type)
    )

    original_names = set(original_names)

    if list(mapping) != transformed_names:

        raise ValueError(
            "Ordem ou nomes das features invalidos."
        )

    originals = {
        item["original_name"]
        for item in mapping.values()
        if not item["is_missing_indicator"]
    }

    if originals != original_names:

        raise ValueError(
            "Mapeamento original incompleto."
        )

    indicators = [
        item for item in mapping.values()
        if item["is_missing_indicator"]
    ]

    if len(indicators) != 114:

        raise ValueError(
            "Quantidade de indicadores invalida."
        )

    counts = Counter(
        item["category"]
        for item in mapping.values()
    )

    if dict(counts) != EXPECTED_CATEGORY_COUNTS:

        raise ValueError(
            f"Categorias inconsistentes: {counts}"
        )

    labels = [
        item["label"]
        for item in mapping.values()
    ]

    if any(not label.strip() for label in labels):

        raise ValueError(
            "Existem descricoes vazias."
        )

    if len(set(labels)) != len(labels):

        raise ValueError(
            "Existem descricoes duplicadas."
        )

    return True


def get_mapping_summary(
    model_type="scientific",
):

    mapping = build_feature_mapping(
        model_type=model_type
    )

    summary = {}

    for category, label in CATEGORY_NAMES.items():

        items = [
            item for item in mapping.values()
            if item["category"] == category
        ]

        missing_count = sum(
            item["is_missing_indicator"]
            for item in items
        )

        summary[category] = {
            "label": label,
            "original_features": (
                len(items) - missing_count
            ),
            "missing_indicators": missing_count,
            "total": len(items),
        }

    return summary


def main():

    mapping = build_feature_mapping()

    summary = get_mapping_summary()

    print("=" * 60)
    print("PREDICTGOAL - FEATURE MAPPER")
    print("=" * 60)

    print("Features mapeadas:", len(mapping))

    print(
        "Validacao:",
        validate_feature_mapping(mapping),
    )

    print("\nCATEGORIAS ESTATISTICAS\n")

    for category, item in summary.items():

        print(item["label"])

        print(
            "  Originais:",
            item["original_features"],
        )

        print(
            "  Indicadores:",
            item["missing_indicators"],
        )

        print("  Total:", item["total"])

    print("\nEXEMPLOS DE MAPEAMENTO\n")

    examples = [
        "home_last_5_win_rate",
        "away_venue_last_5_avg_goals_scored",
        "h2h_last_10_home_wins",
        "standings_position_advantage",
        "home_elo",
        "diff_last_5_points_per_game",
        "missingindicator_home_last_5_win_rate",
    ]

    for name in examples:

        print(name)

        print(" ", mapping[name]["label"])

    print("\nMapeamento concluido com sucesso.")


if __name__ == "__main__":

    main()