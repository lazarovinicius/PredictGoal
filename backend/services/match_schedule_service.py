from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from backend.preprocessing.team_names import normalize_team


BASE_DIR = Path(__file__).resolve().parents[2]

FIXTURES_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "open_matchday"
    / "premier_league"
    / "fixtures_2627.csv"
)

SOURCE_TIMEZONE = "Europe/Paris"
DISPLAY_TIMEZONE = "America/Sao_Paulo"


def load_match_schedule():

    if not FIXTURES_PATH.exists():
        return {}

    fixtures = pd.read_csv(FIXTURES_PATH)

    schedule = {}

    for row in fixtures.itertuples(index=False):

        if pd.isna(row.time) or pd.isna(row.date):
            continue

        home_team = normalize_team(row.home)
        away_team = normalize_team(row.away)

        date = pd.Timestamp(row.date).normalize()

        timestamp = pd.to_datetime(
            f"{date.date()} {row.time}",
            errors="coerce",
        )

        if pd.isna(timestamp):
            continue

        timestamp = timestamp.tz_localize(
            ZoneInfo(SOURCE_TIMEZONE)
        )

        timestamp = timestamp.tz_convert(
            ZoneInfo(DISPLAY_TIMEZONE)
        )

        key = (
            date.date(),
            home_team,
            away_team,
        )

        schedule[key] = {
            "data": timestamp.date(),
            "hora": timestamp.time(),
        }

    return schedule


def get_match_schedule(
    date,
    home_team,
    away_team,
    schedule=None,
):

    if schedule is None:
        schedule = load_match_schedule()

    key = (
        pd.Timestamp(date).date(),
        normalize_team(home_team),
        normalize_team(away_team),
    )

    return schedule.get(
        key,
        {
            "data": pd.Timestamp(date).date(),
            "hora": None,
        },
    )