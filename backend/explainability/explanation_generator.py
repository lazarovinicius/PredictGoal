from backend.explainability.match_explainer import (
    explain_match,
)


MIN_DISPLAY_CONTRIBUTION_PP = 0.01


def format_number(value, decimals=2):

    return f"{value:.{decimals}f}".replace(
        ".", ","
    )


def format_percentage(value):

    return f"{format_number(value)}%"


def format_contribution(value):

    sign = "+" if value > 0 else ""

    return (
        f"{sign}{format_number(value)} p.p."
    )


def get_outcome_label(
    class_name,
    home_team,
    away_team,
):

    labels = {
        "home_win": f"vitória de {home_team}",
        "away_win": f"vitória de {away_team}",
        "draw": "empate",
    }

    if class_name not in labels:

        raise ValueError(
            f"Classe desconhecida: {class_name}"
        )

    return labels[class_name]


def generate_category_sentence(
    category,
    outcome,
):

    contribution = category["contribution_pp"]

    label = category["label"]

    magnitude = format_number(
        abs(contribution)
    )

    if abs(contribution) < (
        MIN_DISPLAY_CONTRIBUTION_PP
    ):

        return (
            f"A categoria {label} apresentou "
            f"influência líquida desprezível "
            f"na previsão de {outcome}."
        )

    if contribution > 0:

        direction = "aumentou"

    else:

        direction = "reduziu"

    return (
        f"A categoria {label} {direction} "
        f"em {magnitude} pontos percentuais "
        f"a probabilidade atribuída pelo "
        f"modelo ao resultado: {outcome}."
    )


def generate_factor_sentence(
    factor,
    outcome,
):

    label = factor["label"]

    contribution = factor["contribution_pp"]

    magnitude = format_number(
        abs(contribution)
    )

    if abs(contribution) < (
        MIN_DISPLAY_CONTRIBUTION_PP
    ):

        return (
            f"O fator {label} apresentou "
            f"influência desprezível "
            f"na previsão de {outcome}."
        )

    direction = (
        "aumentou" if contribution > 0
        else "reduziu"
    )

    if factor["is_missing_indicator"]:

        status = (
            "ausente" if factor["is_missing"]
            else "disponível"
        )

        context = (
            f"O indicador informa que "
            f"o dado original estava {status}. "
        )

    elif factor["is_imputed"]:

        context = (
            "O dado original estava ausente "
            "e foi preenchido pelo "
            "pré-processamento. "
        )

    else:

        context = ""

    return (
        f"O fator {label} {direction} "
        f"em {magnitude} pontos percentuais "
        f"a probabilidade atribuída pelo "
        f"modelo ao resultado: {outcome}. "
        f"{context}"
    ).strip()


def generate_data_quality_sentence(quality):

    total = quality["original_features"]

    available = quality["available_features"]

    missing = quality["missing_features"]

    completeness = format_percentage(
        quality["completeness_percentage"]
    )

    if missing == 0:

        return (
            f"Todas as {total} características "
            f"originais estão disponíveis. "
            f"Completude dos dados: {completeness}."
        )

    return (
        f"Das {total} características originais, "
        f"{available} estão disponíveis e "
        f"{missing} estão ausentes. "
        f"Completude dos dados: {completeness}. "
        f"Os valores ausentes foram tratados "
        f"pelo pré-processamento do modelo."
    )

def generate_match_analysis(
    X,
    home_team,
    away_team,
    top_n=5,
    model_type="scientific",
):

    if (
        not isinstance(home_team, str)
        or not isinstance(away_team, str)
        or not home_team.strip()
        or not away_team.strip()
    ):
        raise ValueError(
            "Informe os nomes das equipes."
        )

    home_team = home_team.strip()
    away_team = away_team.strip()

    if home_team.casefold() == away_team.casefold():

        raise ValueError(
            "As equipes devem ser diferentes."
        )

    result = explain_match(
        X,
        top_n=top_n,
        model_type=model_type,
    )

    predicted_class = result["predicted_class"]

    probability = result[
        "predicted_probability_percentage"
    ]

    outcome = get_outcome_label(
        predicted_class,
        home_team,
        away_team,
    )

    probabilities = result["probabilities"]

    tied_classes = [
        name for name, value in probabilities.items()
        if value == probabilities[predicted_class]
    ]

    if len(tied_classes) > 1:

        summary = (
            "O modelo apresentou resultados "
            "empatados na maior probabilidade, "
            "sem um favorito único."
        )

    else:

        summary = (
            f"Na partida entre {home_team} "
            f"e {away_team}, o resultado "
            f"mais provável segundo o modelo "
            f"é {outcome}, com "
            f"{format_percentage(probability)}."
        )

    analyses = {}

    for class_name, explanation in (
        result["explanations"].items()
    ):

        class_outcome = get_outcome_label(
            class_name,
            home_team,
            away_team,
        )

        analyses[class_name] = {
            "outcome": class_outcome,

            "probability": explanation[
                "probability"
            ],

            "base_probability": explanation[
                "base_probability"
            ],

            "total_contribution_pp": explanation[
                "total_contribution_pp"
            ],

            "positive_factors": [
                generate_factor_sentence(
                    factor,
                    class_outcome,
                )
                for factor in explanation[
                    "positive_factors"
                ]
            ],

            "negative_factors": [
                generate_factor_sentence(
                    factor,
                    class_outcome,
                )
                for factor in explanation[
                    "negative_factors"
                ]
            ],

            "categories": [
                generate_category_sentence(
                    category,
                    class_outcome,
                )
                for category in explanation[
                    "categories"
                ]
            ],
        }

    return {
        "home_team": home_team,

        "away_team": away_team,

        "predicted_class": predicted_class,

        "tied_classes": tied_classes,

        "summary": summary,

        "probabilities": probabilities,

        "analyses": analyses,

        "data_quality": result["data_quality"],

        "data_quality_text": (
            generate_data_quality_sentence(
                result["data_quality"]
            )
        ),

        "limitations": (
            "As probabilidades são estimativas "
            "estatísticas e não garantem o "
            "resultado da partida. As contribuições "
            "SHAP explicam o comportamento do "
            "modelo, não relações de causalidade. "
            "Características relacionadas podem "
            "compartilhar informações."
        ),

        "additivity_valid": result[
            "additivity_valid"
        ],
    }