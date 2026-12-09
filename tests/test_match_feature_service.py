import numpy as np
import pandas as pd
import pytest

from unittest.mock import patch

from backend.ml.split_data import load_dataset

from backend.services.match_feature_service import (
    load_match_catalog,
    find_match,
    get_pre_match_history,
    generate_match_features,
    predict_match_by_id,
    get_operational_original_feature_names,
)


MATCH_ID = "2022-23_arsenal_manchester_city"


@pytest.fixture(scope="module")
def catalog():

    return load_match_catalog()


@pytest.fixture(scope="module")
def generated():

    return generate_match_features(MATCH_ID)


def test_catalog_size(catalog):

    assert len(catalog) == 3800


def test_catalog_unique_ids(catalog):

    assert not catalog["match_id"].duplicated().any()


def test_find_match(catalog):

    match = find_match(catalog, MATCH_ID)

    assert match.home_team == "Arsenal"
    assert match.away_team == "Manchester City"


def test_invalid_match_id(catalog):

    with pytest.raises(KeyError):

        find_match(catalog, "partida_inexistente")


def test_feature_dimensions(generated):

    assert generated.shape == (1, 251)


def test_feature_order(generated):

    expected = get_operational_original_feature_names()

    assert generated.columns[6:].tolist() == expected


def test_no_result_columns(generated):

    forbidden = {
        "target",
        "result",
        "home_goals",
        "away_goals",
        "total_goals",
    }

    assert forbidden.isdisjoint(generated.columns)


def test_history_temporal_cutoff(catalog):

    cutoff = pd.Timestamp("2023-02-15")

    history = get_pre_match_history(
        catalog,
        cutoff,
    )

    assert (history["date"] < cutoff).all()

    assert history["status"].eq("finished").all()


def test_no_infinite_features(generated):

    cols = get_operational_original_feature_names()

    values = generated[cols].to_numpy(dtype=float)

    assert not np.isinf(values).any()

def test_training_equivalence(generated):

    dataset = load_dataset()

    original = dataset.loc[
        dataset["match_id"] == MATCH_ID
    ]

    cols = get_operational_original_feature_names()

    np.testing.assert_allclose(
        original[cols].to_numpy(dtype=float),
        generated[cols].to_numpy(dtype=float),
        atol=1e-10,
        rtol=0,
        equal_nan=True,
    )


def test_future_results_do_not_change_features(
    catalog,
    generated,
):

    modified = catalog.copy()

    cutoff = pd.Timestamp("2023-02-15")

    mask = modified["date"] >= cutoff

    assert mask.any()

    modified.loc[mask, "home_goals"] = 20
    modified.loc[mask, "away_goals"] = 0
    modified.loc[mask, "target"] = 2
    modified.loc[mask, "result"] = "H"
    modified.loc[mask, "total_goals"] = 20

    with patch(
        "backend.services.match_feature_service.load_match_catalog",
        return_value=modified,
    ):

        recalculated = generate_match_features(
            MATCH_ID
        )

    pd.testing.assert_frame_equal(
        generated,
        recalculated,
    )


def test_prediction_by_id():

    result = predict_match_by_id(MATCH_ID)

    assert result["match"]["match_id"] == MATCH_ID

    assert result["model"]["name"] == (
        "random_forest_operational"
    )

    assert result["validation"]["additivity_valid"]

    assert np.isclose(
        result["validation"]["probability_sum"],
        1.0,
    )


def test_invalid_prediction_id():

    with pytest.raises(KeyError):

        predict_match_by_id("partida_inexistente")