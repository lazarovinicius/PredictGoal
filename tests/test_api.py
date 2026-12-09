import numpy as np
import pandas as pd
import pytest

from backend.api import (
    listar_campeonatos,
    listar_temporadas,
    listar_partidas,
    obter_partida,
    estatisticas_partida,
    probabilidades,
    explicacao_shap,
    metricas_modelo,
    USANDO_DADOS_FALSOS,
    MODO_DEMONSTRACAO_HISTORICA,
    TEMPORADA_ATUAL_DISPONIVEL,
)

from unittest.mock import patch


MATCH_ID = "2022-23_arsenal_manchester_city"


@pytest.fixture(scope="module")
def statistics():

    return estatisticas_partida(MATCH_ID)


@pytest.fixture(scope="module")
def probabilities():

    return probabilidades(MATCH_ID)


@pytest.fixture(scope="module")
def shap_response():

    return explicacao_shap(MATCH_ID)


def test_api_configuration():

    assert USANDO_DADOS_FALSOS is False

    assert MODO_DEMONSTRACAO_HISTORICA is True

    assert TEMPORADA_ATUAL_DISPONIVEL is False


def test_leagues():

    assert listar_campeonatos() == ["Premier League"]


def test_seasons():

    seasons = listar_temporadas()

    assert len(seasons) == 10
    assert seasons[0] == "2025-26"
    assert seasons[-1] == "2016-17"


def test_match_listing():

    matches = listar_partidas(
        "2025-08-01",
        "2026-05-31",
    )

    assert len(matches) == 380

    assert matches.columns.tolist() == [
        "partida_id",
        "data",
        "hora",
        "campeonato",
        "mandante",
        "visitante",
        "estadio",
    ]


def test_league_filter():

    matches = listar_partidas(
        "2025-08-01",
        "2026-05-31",
        campeonatos=["La Liga"],
    )

    assert matches.empty


def test_invalid_date_interval():

    with pytest.raises(ValueError):

        listar_partidas(
            "2026-05-31",
            "2025-08-01",
        )


def test_match_details():

    match = obter_partida(MATCH_ID)

    assert match["mandante"] == "Arsenal"

    assert match["visitante"] == "Manchester City"

    assert match["hora"] is None

    assert match["estadio"] is None


def test_unknown_match():

    with pytest.raises(KeyError):

        obter_partida("partida_inexistente")

def test_statistics_structure(statistics):

    assert set(statistics) == {
        "mandante",
        "visitante",
        "confrontos_diretos",
    }


def test_recent_form_consistency(statistics):

    for side in ("mandante", "visitante"):

        team = statistics[side]

        assert len(team["ultimos_5"]) == 5

        assert len(team["ultimos_10"]) == 10

        assert (
            team["ultimos_5"]
            == team["ultimos_10"][:5]
        )


def test_venue_statistics(statistics):

    for side in ("mandante", "visitante"):

        for venue in (
            "como_mandante",
            "como_visitante",
        ):

            data = statistics[side][venue]

            assert data["jogos"] == 10

            assert (
                data["vitorias"]
                + data["empates"]
                + data["derrotas"]
                == data["jogos"]
            )

            expected = (
                3 * data["vitorias"]
                + data["empates"]
            ) / (3 * data["jogos"])

            assert np.isclose(
                data["aproveitamento"],
                expected,
            )


def test_unavailable_statistics(statistics):

    fields = [
        "finalizacoes_media",
        "finalizacoes_no_alvo_media",
        "posse_media",
        "escanteios_media",
    ]

    for side in ("mandante", "visitante"):

        for field in fields:

            assert statistics[side][field] is None


def test_head_to_head(statistics):

    matches = statistics["confrontos_diretos"]

    assert len(matches) == 6

    assert (
        pd.to_datetime(matches["data"])
        < pd.Timestamp("2023-02-15")
    ).all()

def test_probability_structure(probabilities):

    assert set(probabilities) == {
        "vitoria_mandante",
        "empate",
        "vitoria_visitante",
    }


def test_probability_values(probabilities):

    assert all(
        0 <= value <= 1
        for value in probabilities.values()
    )

    assert np.isclose(
        sum(probabilities.values()),
        1.0,
    )


def test_shap_structure(shap_response):

    contributions = shap_response["contribuicoes"]

    assert len(contributions) == 359

    assert contributions.columns.tolist() == [
        "feature",
        "valor_feature",
        "valor_shap",
        "valor_original",
        "valor_imputado",
        "indicador_ausencia",
        "categoria",
    ]

    assert contributions[
        "indicador_ausencia"
    ].sum() == 114


def test_shap_additivity(
    shap_response,
    probabilities,
):

    reconstructed = (
        shap_response["valor_base"]
        + shap_response["contribuicoes"][
            "valor_shap"
        ].sum()
    )

    assert shap_response["classe"] == "away_win"

    assert np.isclose(
        reconstructed,
        probabilities["vitoria_visitante"],
        atol=1e-10,
        rtol=0,
    )


def test_invalid_shap_class():

    with pytest.raises(ValueError):

        explicacao_shap(
            MATCH_ID,
            classe="invalid",
        )


def test_model_metrics():

    metrics = metricas_modelo()

    assert metrics["partidas_treino"] == 3040

    assert metrics["partidas_teste"] == 760

    assert np.isclose(
        metrics["acuracia"],
        387 / 760,
    )

    assert metrics["log_loss"] > 0

    assert 0 <= metrics["brier_score"] <= 2


def test_model_metrics_governance():

    metrics = metricas_modelo()

    assert metrics["modelo_avaliado"] == "scientific"

    assert metrics["operacional_avaliado"] is False

    assert metrics["partidas_treino_operacional"] == 3800

def test_probabilities_without_shap():

    with patch(
        "backend.explainability.shap_engine.calculate_shap_values",
        side_effect=RuntimeError(
            "Execucao SHAP bloqueada"
        ),
    ) as blocked:

        result = probabilidades(MATCH_ID)

        assert np.isclose(
            sum(result.values()),
            1.0,
        )

        blocked.assert_not_called()

def test_model_metrics_dates():

    metrics = metricas_modelo()

    assert metrics[
        "data_avaliacao_cientifica"
    ] is None

    assert (
        metrics["atualizado_em"]
        == metrics["data_treinamento_operacional"]
    )

    assert metrics[
        "referencia_atualizado_em"
    ] == "treinamento_operacional"