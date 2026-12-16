"""Offline FastAPI TestClient tests for all 12 AlphaFlow endpoints (sample mode only)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.schemas import DISCLAIMER
from src.models.train_all import train_all


@pytest.fixture(scope="module")
def sample_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train all models once on frozen data/sample/ for fast offline API tests."""
    tmp = tmp_path_factory.mktemp("api_models")
    models_dir = tmp / "models"
    results_csv = tmp / "results.csv"
    train_all(
        mode="sample",
        models_dir=models_dir,
        results_csv=results_csv,
        save_plots=False,
        write_markdown=False,
    )
    return models_dir


@pytest.fixture(scope="module")
def client(sample_models_dir: Path) -> TestClient:
    app = create_app(models_dir=sample_models_dir, data_mode="sample")
    with TestClient(app) as tc:
        yield tc


def test_health_and_data_status(client: TestClient) -> None:
    dash = client.get("/")
    assert dash.status_code == 200
    assert "AlphaFlow" in dash.text

    syms = client.get("/symbols")
    assert syms.status_code == 200
    assert syms.json()["data"]["count"] >= 8

    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["data_mode"] == "sample"
    assert body["missing_models"] == []
    assert "classification" in body["loaded_models"]
    assert body["disclaimer"] == DISCLAIMER

    ds = client.get("/data/status")
    assert ds.status_code == 200
    ds_data = ds.json()["data"]
    assert ds_data["unique_symbols"] >= 8

    # Regression check: live signals must use the latest trading date, not drop the last 5 days
    sig = client.get("/signals/top?n=10")
    assert sig.status_code == 200
    latest_signal_date = max(row["date"] for row in sig.json()["data"]["signals"])
    assert latest_signal_date == ds_data["stocks_date_range"][1]


def test_missing_model_returns_503(tmp_path: Path) -> None:
    empty_app = create_app(models_dir=tmp_path / "no_models", data_mode="sample")
    with TestClient(empty_app) as tc:
        h = tc.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert len(h.json()["missing_models"]) == 8

        r = tc.post("/predict/direction", json={"symbol": "OGDC"})
        assert r.status_code == 503
        assert "not loaded" in r.json()["detail"].lower()


def test_predict_direction_json_and_batch_csv(client: TestClient) -> None:
    # By symbol
    r1 = client.post("/predict/direction", json={"symbol": "OGDC"})
    assert r1.status_code == 200
    d1 = r1.json()["data"]
    assert d1["symbol"] == "OGDC"
    assert d1["predicted_direction"] in {"UP", "DOWN"}
    assert 0.0 <= d1["prob_up_5d"] <= 1.0

    # By explicit features
    r2 = client.post("/predict/direction", json={"features": {"ret_1d": 0.01, "rsi_14": 55.0}})
    assert r2.status_code == 200
    assert r2.json()["data"]["symbol"] == "CUSTOM"

    # Batch CSV upload by symbol
    csv_bytes = b"symbol\nOGDC\nHBL\nLUCK\n"
    r3 = client.post(
        "/predict/direction/batch",
        files={"file": ("batch.csv", csv_bytes, "text/csv")},
    )
    assert r3.status_code == 200
    assert r3.json()["data"]["count"] == 3


def test_predict_return_numeric_features(client: TestClient) -> None:
    r = client.post(
        "/predict/return",
        json={"ret_1d": 0.005, "ret_5d": 0.02, "vol_20d": 0.28, "rsi_14": 52.0},
    )
    assert r.status_code == 200
    d = r.json()["data"]
    assert "predicted_return_5d" in d
    assert d["predicted_volatility_5d"] >= 0.0
    assert r.json()["disclaimer"] == DISCLAIMER


def test_forecast_segments_similar_recommend_rules_signals_backtest(client: TestClient) -> None:
    fc = client.get("/forecast/KSE100?horizon=5")
    assert fc.status_code == 200
    assert len(fc.json()["data"]["forecast"]) == 5

    seg = client.get("/segments/OGDC")
    assert seg.status_code == 200
    assert seg.json()["data"]["symbol"] == "OGDC"

    sim = client.get("/similar-stocks/OGDC?top_n=3")
    assert sim.status_code == 200
    assert len(sim.json()["data"]["similar_stocks"]) == 3

    rec = client.post(
        "/recommend",
        json={"risk_profile": "moderate", "holdings": ["OGDC"], "top_n": 3},
    )
    assert rec.status_code == 200
    recs = rec.json()["data"]["recommendations"]
    assert len(recs) == 3
    assert all(x["symbol"] != "OGDC" for x in recs)

    rules = client.get("/rules?limit=5")
    assert rules.status_code == 200
    assert isinstance(rules.json()["data"]["rules"], list)

    sig = client.get("/signals/top?n=5")
    assert sig.status_code == 200
    assert sig.json()["data"]["count"] == 5
    assert "model_skill_note" in sig.json()["data"]

    bt = client.get("/backtest/summary")
    assert bt.status_code == 200
    bt_data = bt.json()["data"]
    assert "strategy_net" in bt_data
    assert "weekly_spearman_ic" in bt_data
    assert "monte_carlo_random_baseline" in bt_data
    assert "model_skill_note" in bt_data
    assert "simple_benchmarks" in bt_data

    comp = client.get("/company/OGDC?horizon=5")
    assert comp.status_code == 200
    c_data = comp.json()["data"]
    assert c_data["symbol"] == "OGDC"
    assert c_data["close"] > 0
    assert len(c_data["forecast"]) == 5

    plan = client.post(
        "/invest/plan",
        json={"risk_level": "moderate", "budget_pkr": 100000, "top_n": 3},
    )
    assert plan.status_code == 200
    p_data = plan.json()["data"]
    assert len(p_data["invest_in"]) == 3
    assert len(p_data["avoid"]) == 3
    assert p_data["invest_in"][0]["allocated_pkr"] >= p_data["invest_in"][-1]["allocated_pkr"]
