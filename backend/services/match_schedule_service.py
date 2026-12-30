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

    from backend.services.football_data_service import (
        carregar_horarios_football,
    )

    return carregar_horarios_football()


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