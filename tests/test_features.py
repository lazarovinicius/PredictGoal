import math

import pandas as pd
import pytest

from backend.features.team_form import (
    calculate_team_form,
)

from backend.features.home_away import (
    calculate_venue_form,
)

from backend.features.head_to_head import (
    calculate_head_to_head,
)

from backend.features.standings import (
    calculate_standings,
)

from backend.features.elo_rating import (
    expected_score,
    update_ratings,
    calculate_elo_ratings,
)

from backend.features.build_features import (
    build_match_features,
    METADATA_COLUMNS,
    EXPECTED_FEATURES,
)


@pytest.fixture
def matches():

    records = [
        ("m1", "2025-08-01", "A", "B", 2, 0),
        ("m2", "2025-08-08", "B", "A", 1, 1),
        ("m3", "2025-08-15", "A", "C", 0, 1),
        ("m4", "2025-08-22", "A", "B", 3, 0),
        ("m5", "2025-08-29", "C", "A", 0, 2),
    ]

    dataset = []

    for index, record in enumerate(records, 1):

        match_id, date, home, away, hg, ag = record

        target = (
            2 if hg > ag
            else 1 if hg == ag
            else 0
        )

        dataset.append({
            "match_id": match_id,
            "season": "2025-26",
            "date": pd.Timestamp(date),
            "round": index,
            "home_team": home,
            "away_team": away,
            "home_goals": hg,
            "away_goals": ag,
            "target": target,
            "status": "finished",
        })

    return pd.DataFrame(dataset)


def test_recent_form(matches):

    stats = calculate_team_form(
        matches,
        "A",
        "2025-08-22",
        window=5,
    )

    assert stats["games"] == 3
    assert stats["wins"] == 1
    assert stats["draws"] == 1
    assert stats["losses"] == 1
    assert stats["goals_scored"] == 3
    assert stats["goals_conceded"] == 2
    assert stats["points"] == 4


def test_no_history(matches):

    stats = calculate_team_form(
        matches,
        "A",
        "2025-07-01",
    )

    assert stats["games"] == 0
    assert stats["points"] == 0
    assert stats["win_rate"] is None
    assert stats["avg_goals_scored"] is None


def test_home_form(matches):

    stats = calculate_venue_form(
        matches,
        "A",
        "2025-08-22",
        venue="home",
    )

    assert stats["games"] == 2
    assert stats["wins"] == 1
    assert stats["losses"] == 1
    assert stats["points"] == 3


def test_away_form(matches):

    stats = calculate_venue_form(
        matches,
        "A",
        "2025-08-22",
        venue="away",
    )

    assert stats["games"] == 1
    assert stats["draws"] == 1
    assert stats["points"] == 1


def test_head_to_head(matches):

    stats = calculate_head_to_head(
        matches,
        "A",
        "B",
        "2025-08-22",
    )

    assert stats["games"] == 2
    assert stats["home_wins"] == 1
    assert stats["away_wins"] == 0
    assert stats["draws"] == 1
    assert stats["home_goals"] == 3
    assert stats["away_goals"] == 1


def test_head_to_head_same_venue(matches):

    stats = calculate_head_to_head(
        matches,
        "A",
        "B",
        "2025-08-22",
        same_venue=True,
    )

    assert stats["games"] == 1
    assert stats["home_wins"] == 1


def test_standings(matches):

    table = calculate_standings(
        matches,
        "2025-26",
        "2025-08-22",
    )

    team_a = table.loc[
        table["team"] == "A"
    ].iloc[0]

    assert team_a["games"] == 3
    assert team_a["points"] == 4
    assert team_a["position"] == 1

    assert table["games"].sum() == 6
    assert table["goal_difference"].sum() == 0


def test_initial_standings(matches):

    table = calculate_standings(
        matches,
        "2025-26",
        "2025-07-01",
    )

    assert table["games"].sum() == 0
    assert table["points"].sum() == 0
    assert table["position"].eq(1).all()


def test_elo_expected_score():

    assert expected_score(
        1500, 1500, 0
    ) == 0.5


def test_elo_update():

    result = update_ratings(
        1500,
        1500,
        2,
        0,
        home_advantage=0,
    )

    assert result == (1510.0, 1490.0)


def test_elo_conservation(matches):

    ratings = calculate_elo_ratings(
        matches,
        "2025-08-22",
    )

    assert math.isclose(
        sum(ratings.values()),
        len(ratings) * 1500,
        abs_tol=1e-6,
    )


def generate_features(
    dataset,
    match_id="m4",
):

    match = next(
        dataset.loc[
            dataset["match_id"] == match_id
        ].itertuples(index=False)
    )

    history = dataset.loc[
        dataset["date"] < match.date
    ]

    standings = calculate_standings(
        dataset,
        match.season,
        match.date,
    )

    ratings = calculate_elo_ratings(
        dataset,
        match.date,
    )

    record = build_match_features(
        history,
        match,
        standings,
        ratings,
    )

    return pd.Series({
        key: value
        for key, value in record.items()
        if key not in METADATA_COLUMNS
    })


def test_feature_count(matches):

    features = generate_features(matches)

    assert len(features) == EXPECTED_FEATURES


def test_future_results_do_not_change_features(
    matches,
):

    original = generate_features(matches)

    modified = matches.copy()

    future_mask = (
        modified["date"]
        >= pd.Timestamp("2025-08-22")
    )

    modified.loc[
        future_mask, "home_goals"
    ] = 0

    modified.loc[
        future_mask, "away_goals"
    ] = 10

    modified.loc[
        future_mask, "target"
    ] = 0

    recalculated = generate_features(modified)

    pd.testing.assert_series_equal(
        original,
        recalculated,
    )


def test_past_results_change_features(matches):

    original = generate_features(matches)

    modified = matches.copy()

    modified.loc[
        modified["match_id"] == "m1",
        "home_goals",
    ] = 0

    modified.loc[
        modified["match_id"] == "m1",
        "away_goals",
    ] = 3

    modified.loc[
        modified["match_id"] == "m1",
        "target",
    ] = 0

    recalculated = generate_features(modified)

    assert not original.equals(recalculated)

    assert (
        original["home_last_5_points"]
        != recalculated["home_last_5_points"]
    )


def test_invalid_window(matches):

    with pytest.raises(ValueError):

        calculate_team_form(
            matches,
            "A",
            "2025-08-22",
            window=0,
        )


def test_invalid_venue(matches):

    with pytest.raises(ValueError):

        calculate_venue_form(
            matches,
            "A",
            "2025-08-22",
            venue="invalid",
        )
