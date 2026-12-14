import numpy as np
import pandas as pd
import pytest

from backend.features.build_features import load_matches

from backend.experiments.v2.features.opponent_strength import (
    build_elo_history,
)

from backend.experiments.v2.features.feature_builder import (
    build_advanced_features,
)

from backend.experiments.v2.features.poisson_model import (
    calculate_poisson_probabilities,
)

from backend.experiments.v2.features.performance_trends import (
    calculate_slope,
)


@pytest.fixture(scope="module")
def matches():
    return load_matches()


@pytest.fixture(scope="module")
def elo_history(matches):
    return build_elo_history(matches)


def assert_features_equal(first, second):

    assert list(first) == list(second)

    np.testing.assert_allclose(
        list(first.values()),
        list(second.values()),
        rtol=0,
        atol=1e-10,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "home,away,date",
    [
        ("Arsenal", "Manchester City", "2023-02-15"),
        ("Burnley", "Swansea City", "2016-08-13"),
    ],
)
def test_feature_structure(
    matches, elo_history, home, away, date
):
    features = build_advanced_features(
        matches, elo_history, home, away, date
    )

    assert len(features) == 243

    values = np.asarray(
        list(features.values()),
        dtype=float,
    )

    assert not np.isinf(values).any()


@pytest.mark.parametrize(
    "date",
    [
        "2019-01-01",
        "2021-01-01",
        "2023-02-15",
    ],
)
def test_future_data_leakage(
    matches, elo_history, date
):
    cutoff = pd.Timestamp(date)

    original = build_advanced_features(
        matches,
        elo_history,
        "Arsenal",
        "Manchester City",
        date,
    )

    modified = matches.copy()

    mask = pd.to_datetime(
        modified["date"]
    ).dt.normalize() > cutoff

    assert mask.any()

    modified.loc[mask, "home_goals"] = 15
    modified.loc[mask, "away_goals"] = 0

    modified_elo = build_elo_history(modified)

    changed = build_advanced_features(
        modified,
        modified_elo,
        "Arsenal",
        "Manchester City",
        date,
    )

    assert_features_equal(original, changed)


def test_same_day_leakage(matches, elo_history):

    date = "2023-02-15"

    original = build_advanced_features(
        matches,
        elo_history,
        "Arsenal",
        "Manchester City",
        date,
    )

    modified = matches.copy()

    mask = pd.to_datetime(
        modified["date"]
    ).dt.normalize() == pd.Timestamp(date)

    assert mask.any()

    modified.loc[mask, "home_goals"] = 0
    modified.loc[mask, "away_goals"] = 15

    modified_elo = build_elo_history(modified)

    changed = build_advanced_features(
        modified,
        modified_elo,
        "Arsenal",
        "Manchester City",
        date,
    )

    assert_features_equal(original, changed)

@pytest.mark.parametrize(
    "home,away",
    [
        (1.5, 1.5),
        (2.0, 0.8),
        (0.0, 0.0),
        (0.0, 2.0),
        (2.0, 0.0),
    ],
)
def test_poisson_probability_sum(home, away):

    result = calculate_poisson_probabilities(
        home, away
    )

    total = (
        result["home_win"]
        + result["draw"]
        + result["away_win"]
    )

    assert total == pytest.approx(1.0)

    assert (
        result["over_2_5"]
        + result["under_2_5"]
    ) == pytest.approx(1.0)

    for key in (
        "home_win",
        "draw",
        "away_win",
        "both_teams_score",
    ):
        assert 0 <= result[key] <= 1


def test_poisson_symmetry():

    result = calculate_poisson_probabilities(
        1.5, 1.5
    )

    assert result["home_win"] == pytest.approx(
        result["away_win"]
    )


def test_poisson_zero_goals():

    result = calculate_poisson_probabilities(
        0.0, 0.0
    )

    assert result["draw"] == pytest.approx(1.0)
    assert result["score_0_0"] == pytest.approx(1.0)
    assert result["home_win"] == pytest.approx(0.0)
    assert result["away_win"] == pytest.approx(0.0)


def test_poisson_missing_values():

    result = calculate_poisson_probabilities(
        np.nan, 1.5
    )

    assert all(
        np.isnan(value)
        for value in result.values()
    )


def test_poisson_negative_goals():

    with pytest.raises(ValueError):
        calculate_poisson_probabilities(-1, 2)


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1, 2, 3, 4, 5], 1.0),
        ([5, 4, 3, 2, 1], -1.0),
        ([2, 2, 2, 2, 2], 0.0),
    ],
)
def test_performance_trend(values, expected):

    assert calculate_slope(values) == pytest.approx(
        expected, abs=1e-10
    )


def test_insufficient_trend_history():

    assert np.isnan(calculate_slope([1, 2]))