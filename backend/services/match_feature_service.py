import json
import numpy as np
import pandas as pd

from backend.features.build_features import (
    load_matches,
    build_match_features,
    EXPECTED_FEATURES,
)

from backend.features.standings import (
    calculate_standings,
)

from backend.features.elo_rating import (
    calculate_elo_ratings,
)

from backend.explainability.operational_model_loader import (
    get_operational_original_feature_names,
)

from backend.services.prediction_service import (
    predict_match,
)


def load_match_catalog():

    from backend.preprocessing.build_operational_dataset import (
        OUTPUT_DIR,
        calculate_file_hash,
    )

    directory = OUTPUT_DIR / "provisional"
    path = directory / "operational_matches.csv"
    audit_path = directory / "operational_audit.json"

    if not path.exists() or not audit_path.exists():
        return load_matches().copy()

    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if not audit["validation"]["validation_passed"]:
        raise ValueError("Base operacional invalida.")

    expected_hash = audit["output_files"][
        path.name
    ]["sha256"]

    if calculate_file_hash(path) != expected_hash:
        raise ValueError("Integridade da base violada.")

    matches = pd.read_csv(path)

    matches["date"] = pd.to_datetime(
        matches["date"],
        errors="raise",
    ).dt.normalize()

    if matches["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas.")

    return matches.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)


def find_match(matches, match_id):

    selected = matches.loc[
        matches["match_id"] == match_id
    ]

    if selected.empty:
        raise KeyError(
            f"Partida nao encontrada: {match_id}"
        )

    if len(selected) != 1:
        raise ValueError(
            "Identificador de partida duplicado."
        )

    return next(
        selected.itertuples(index=False)
    )


def get_pre_match_history(matches, before_date):

    before_date = pd.Timestamp(
        before_date
    ).normalize()

    today = pd.Timestamp.today().normalize()

    dates = pd.to_datetime(
        matches["date"],
        errors="raise",
    ).dt.normalize()

    history = matches.loc[
        (dates < before_date)
        & (dates < today)
        & (matches["status"] == "finished")
    ].copy()

    history["date"] = dates.loc[history.index]

    return history.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)


def generate_match_features(match_id):

    matches = load_match_catalog()

    match = find_match(
        matches,
        match_id,
    )

    before_date = pd.Timestamp(
        match.date
    ).normalize()

    match = match._replace(
        date=before_date,
        target=None,
    )

    history = get_pre_match_history(
        matches,
        before_date,
    )

    standings_matches = matches.copy()

    future_mask = (
        standings_matches["date"]
        >= pd.Timestamp.today().normalize()
    )

    standings_matches.loc[
        future_mask, "status"
    ] = "scheduled"

    standings = calculate_standings(
        standings_matches,
        match.season,
        before_date,
    )

    ratings = calculate_elo_ratings(
        history,
        before_date,
    )

    record = build_match_features(
        history,
        match,
        standings,
        ratings,
    )

    record.pop("target", None)

    result = pd.DataFrame([record])

    feature_names = (
        get_operational_original_feature_names()
    )

    metadata_columns = [
        "match_id",
        "season",
        "date",
        "round",
        "home_team",
        "away_team",
    ]

    generated_features = [
        column
        for column in result.columns
        if column not in metadata_columns
    ]

    if (
        len(generated_features) != EXPECTED_FEATURES
        or set(generated_features) != set(feature_names)
    ):
        raise ValueError(
            "Caracteristicas geradas incompativeis."
        )

    for column in feature_names:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

    if np.isinf(
        result[feature_names].to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "Caracteristicas com valores infinitos."
        )

    return result[
        metadata_columns + feature_names
    ].copy()


def predict_match_by_id(match_id, top_n=5):

    match_features = generate_match_features(
        match_id
    )

    response = predict_match(
        match_features,
        top_n=top_n,
        model_type="operational",
    )

    return response