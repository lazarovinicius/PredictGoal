import pandas as pd

from backend.services.match_feature_service import (
    generate_match_features,
)

from backend.explainability.match_explainer import (
    explain_match,
)

from backend.explainability.operational_model_loader import (
    get_operational_original_feature_names,
)


def explicacao_shap(partida_id, classe=None):

    match = generate_match_features(partida_id)

    feature_names = (
        get_operational_original_feature_names()
    )

    X = match[feature_names]

    result = explain_match(
        X,
        model_type="operational",
    )

    if classe is None:
        classe = result["predicted_class"]

    if classe not in result["explanations"]:
        raise ValueError(
            f"Classe invalida: {classe}"
        )

    explanation = result["explanations"][classe]

    contributions = []

    for factor in explanation["all_contributions"]:

        contributions.append({
            "feature": factor["label"],
            "valor_feature": factor["transformed_value"],
            "valor_shap": factor["contribution"],
            "valor_original": factor["original_value"],
            "valor_imputado": factor["is_imputed"],
            "indicador_ausencia": factor["is_missing_indicator"],
            "categoria": factor["category_label"],
        })

    return {
        "classe": classe,
        "valor_base": explanation["base_probability"],
        "contribuicoes": pd.DataFrame(contributions),
    }