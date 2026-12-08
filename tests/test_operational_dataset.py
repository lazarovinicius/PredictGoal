import json

import pandas as pd
import pytest

from backend.preprocessing import (
    build_operational_dataset as op,
)


@pytest.fixture(scope="module")
def operational_data():

    historical = op.load_historical_matches()

    results, fixtures, summary = (
        op.load_matchday_data()
    )

    openfootball = (
        op.load_openfootball_matches()
    )

    audit = op.reconcile_sources(
        results,
        fixtures,
        openfootball,
    )

    current = op.build_current_matches(
        results,
        fixtures,
        openfootball,
        audit,
    )

    matches = op.combine_operational_matches(
        historical,
        current,
    )

    statistics = (
        op.build_complementary_statistics(
            results
        )
    )

    return {
        "historical": historical,
        "current": current,
        "matches": matches,
        "statistics": statistics,
        "audit": audit,
    }


def test_historical_matches(operational_data):

    df = operational_data["historical"]

    assert len(df) == 3800
    assert df["season"].nunique() == 10


def test_current_matches(operational_data):

    df = operational_data["current"]

    assert len(df) == 380

    teams = (
        set(df["home_team"])
        | set(df["away_team"])
    )

    assert len(teams) == 20


def test_total_matches(operational_data):

    df = operational_data["matches"]

    assert len(df) == 4180
    assert df["season"].nunique() == 11


def test_no_duplicates(operational_data):

    df = operational_data["matches"]

    assert not df["match_id"].duplicated().any()


def test_finished_matches(operational_data):

    df = operational_data["matches"]

    finished = df[df["status"] == "finished"]

    columns = [
        "home_goals",
        "away_goals",
        "result",
        "target",
    ]

    assert not finished[columns].isna().any().any()


def test_pending_matches(operational_data):

    df = operational_data["matches"]

    pending = df[df["status"] != "finished"]

    columns = [
        "home_goals",
        "away_goals",
        "total_goals",
        "result",
        "target",
    ]

    assert pending[columns].isna().all().all()


def test_statistics_relationship(operational_data):

    current = operational_data["current"]
    statistics = operational_data["statistics"]

    finished = current[
        current["status"] == "finished"
    ]

    assert set(statistics["match_id"]) == set(
        finished["match_id"]
    )


def test_statistics_coverage(operational_data):

    df = operational_data["statistics"]

    assert df[
        "statistics_completeness"
    ].between(0, 1).all()


def test_provisional_records(operational_data):

    current = operational_data["current"]

    assert current["provisional"].all()


def test_source_reconciliation(operational_data):

    audit = operational_data["audit"]

    assert audit["matching_matches"] == 380
    assert not audit["score_differences"]
    assert not audit["round_differences"]
    assert not audit["missing_results"]

def test_reject_pending_with_score(operational_data):

    matches = operational_data["matches"].copy()
    statistics = operational_data["statistics"]

    index = matches[
        matches["status"] != "finished"
    ].index[0]

    matches.loc[index, "home_goals"] = 2

    with pytest.raises(ValueError):
        op.validate_operational_dataset(
            matches, statistics
        )


def test_reject_finished_without_score(operational_data):

    matches = operational_data["matches"].copy()
    statistics = operational_data["statistics"]

    index = matches[
        matches["status"] == "finished"
    ].index[0]

    matches.loc[index, "home_goals"] = pd.NA

    with pytest.raises(ValueError):
        op.validate_operational_dataset(
            matches, statistics
        )


def test_reject_missing_statistics(operational_data):

    matches = operational_data["matches"]
    statistics = operational_data["statistics"].iloc[1:]

    with pytest.raises(ValueError):
        op.validate_operational_dataset(
            matches, statistics
        )


def test_reject_invalid_half_time(operational_data):

    matches = operational_data["matches"]
    statistics = operational_data["statistics"].copy()

    statistics.loc[
        statistics.index[0], "ht_home"
    ] = 999

    with pytest.raises(ValueError):
        op.validate_operational_dataset(
            matches, statistics
        )


def test_operational_validation(operational_data):

    result = op.validate_operational_dataset(
        operational_data["matches"],
        operational_data["statistics"],
    )

    assert result["validation_passed"]
    assert result["duplicates"] == 0


def test_historical_not_provisional(operational_data):

    matches = operational_data["matches"]

    historical = matches[
        matches["season"] != op.SEASON
    ]

    assert not historical["provisional"].any()


def test_exported_files():

    directory = op.OUTPUT_DIR / "provisional"

    for filename in (
        "operational_matches.csv",
        "operational_statistics.csv",
        "operational_audit.json",
    ):
        path = directory / filename

        assert path.exists()
        assert path.stat().st_size > 0


def test_exported_hashes():

    directory = op.OUTPUT_DIR / "provisional"

    audit = json.loads(
        (directory / "operational_audit.json")
        .read_text(encoding="utf-8")
    )

    for filename, info in audit["output_files"].items():

        path = directory / filename

        assert op.calculate_file_hash(path) == (
            info["sha256"]
        )


def test_publication_not_authorized():

    path = (
        op.OUTPUT_DIR
        / "provisional"
        / "operational_audit.json"
    )

    audit = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert audit["governance"]["provisional"]

    assert not audit["governance"][
        "publication_authorized"
    ]


def test_scientific_artifacts_preserved():

    from backend.explainability.model_loader import (
        validate_model_integrity,
    )

    validate_model_integrity()

    expected_hash = (
        "a66daf19128cf7801796d6900b429826"
        "30b9c4153e14e76e1438840f93110ea0"
    )

    assert op.calculate_file_hash(
        op.HISTORICAL_PATH
    ) == expected_hash