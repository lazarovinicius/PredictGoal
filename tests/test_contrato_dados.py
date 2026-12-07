"""Verifica se a fonte de dados do frontend segue o contrato de ``frontend/dados.py``.

Os mesmos testes valem para o backend real: basta trocar o import em ``dados.py``.
"""

from datetime import date, timedelta

import pytest

import dados

HOJE = date.today()


@pytest.fixture
def partida_id():
    partidas = dados.listar_partidas(HOJE - timedelta(days=30), HOJE + timedelta(days=30))
    assert not partidas.empty
    return partidas.iloc[0]["partida_id"]


def test_listar_partidas_colunas_e_filtro():
    camp = dados.listar_campeonatos()[0]
    df = dados.listar_partidas(HOJE, HOJE + timedelta(days=7), [camp])
    assert {"partida_id", "data", "hora", "campeonato", "mandante", "visitante", "estadio"} <= set(df.columns)
    assert (df["campeonato"] == camp).all()
    assert df["data"].between(HOJE, HOJE + timedelta(days=7)).all()
    assert df["partida_id"].is_unique


def test_obter_partida(partida_id):
    assert dados.obter_partida(partida_id)["partida_id"] == partida_id
    with pytest.raises(KeyError):
        dados.obter_partida("nao-existe")


def test_estatisticas(partida_id):
    stats = dados.estatisticas_partida(partida_id)
    for lado, local in (("mandante", "como_mandante"), ("visitante", "como_visitante")):
        t = stats[lado]
        assert len(t["ultimos_5"]) == 5 and len(t["ultimos_10"]) == 10
        assert set(t["ultimos_10"]) <= {"V", "E", "D"}
        d = t[local]
        assert d["vitorias"] + d["empates"] + d["derrotas"] == d["jogos"]
        assert 0 <= d["aproveitamento"] <= 1
    assert {"data", "mandante", "visitante", "gols_mandante", "gols_visitante"} <= set(
        stats["confrontos_diretos"].columns
    )


def test_probabilidades_somam_um(partida_id):
    p = dados.probabilidades(partida_id)
    assert set(p) == {"vitoria_mandante", "empate", "vitoria_visitante"}
    assert sum(p.values()) == pytest.approx(1, abs=1e-3)
    assert all(0 <= v <= 1 for v in p.values())


def test_explicacao_shap(partida_id):
    shap = dados.explicacao_shap(partida_id)
    assert {"feature", "valor_feature", "valor_shap"} <= set(shap["contribuicoes"].columns)
    assert 0 <= shap["valor_base"] <= 1


def test_metricas_modelo():
    m = dados.metricas_modelo()
    assert {"modelo", "acuracia", "log_loss", "brier_score"} <= set(m)
