
import os
import time
import requests
import pandas as pd

from dotenv import load_dotenv
from functools import lru_cache

load_dotenv()

BASE_URL = "https://api.footballapi.org/v1"
COMPETITION = "premier-league"
SEASON = 2026

from threading import RLock

API_LOCK = RLock()
BLOQUEADO_ATE = 0


class LimiteFootballAPI(RuntimeError):
    pass


def api_get(endpoint, params=None):

    global BLOQUEADO_ATE

    with API_LOCK:

        if time.time() < BLOQUEADO_ATE:
            raise LimiteFootballAPI(
                "Consultas temporariamente bloqueadas."
            )

        api_key = os.getenv("FOOTBALL_API_KEY")

        if not api_key:
            raise RuntimeError(
                "FOOTBALL_API_KEY não configurada."
            )

        response = requests.get(
            f"{BASE_URL}/{endpoint.lstrip('/')}",
            headers={"X-API-Key": api_key},
            params=params,
            timeout=30,
        )

        if response.status_code == 429:

            retry_after = response.headers.get(
                "Retry-After", ""
            )

            try:
                espera = max(60, int(retry_after))
            except ValueError:
                espera = 3600

            BLOQUEADO_ATE = time.time() + espera

            raise LimiteFootballAPI(
                "Limite de consultas da API atingido."
            )

        response.raise_for_status()

        return response.json()



def coletar_partidas():
    partidas = []
    pagina = 1

    while True:
        resposta = api_get(
            f"competitions/{COMPETITION}/seasons/{SEASON}/matches",
            params={
                "page": pagina,
                "per_page": 100,
            },
        )

        partidas.extend(resposta["data"])

        proxima = resposta.get("meta", {}).get("next_page")

        if not proxima:
            break

        pagina = proxima
        time.sleep(7)

    df = pd.DataFrame(partidas)

    if df.empty:
        raise RuntimeError("Nenhuma partida encontrada.")

    if df["match_id"].duplicated().any():
        raise RuntimeError("Partidas duplicadas encontradas.")

    df["kickoff_brasilia"] = pd.to_datetime(
        df["kickoff_utc"],
        utc=True,
    ).dt.tz_convert("America/Sao_Paulo")

    return df


@lru_cache(maxsize=380)
def coletar_estatisticas(match_id):
    resposta = api_get(f"matches/{match_id}/stats")
    return resposta["data"]


if __name__ == "__main__":
    partidas = coletar_partidas()

    print("\nFootball API - PredictGoal")
    print("Total de partidas:", len(partidas))
    print(partidas["match_status"].value_counts())

    print("\nColetor funcionando com sucesso!")



def extrair_estatisticas(partidas):
    registros = []

    campos = {
        "shots": "shots",
        "shots_on_target": "target",
        "corners": "corners",
        "possession_pct": "possession",
        "xg": "xg",
        "fouls": "fouls",
        "yellow_cards": "yellow",
        "red_cards": "red",
    }

    for _, partida in partidas.iterrows():
        if partida["match_status"] != "finished":
            continue

        figuras = partida.get("club_figures")

        if not isinstance(figuras, dict):
            figuras = {}

        registro = {
            "api_match_id": partida["match_id"],
            "date": partida["kickoff_brasilia"].date(),
            "home_team": partida["home_club_name"],
            "away_team": partida["away_club_name"],
            "ht_home": partida.get("half_time_home_goals"),
            "ht_away": partida.get("half_time_away_goals"),
        }

        for lado in ("home", "away"):
            dados = figuras.get(lado) or {}

            for origem, destino in campos.items():
                registro[f"{lado}_{destino}"] = dados.get(origem)

        registros.append(registro)

    return pd.DataFrame(registros)
