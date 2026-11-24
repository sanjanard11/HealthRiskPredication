import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest
import store, monitor
from stream_sim import scenario


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB", tmp_path / "test.db")


def feed(pid, kind, seed=1):
    for r in scenario(kind, seed=seed):
        monitor.process_reading(pid, r["heart_rate"], r["spo2"], r["temperature"])


def test_history_is_kept():
    feed("P1", "stable")
    assert len(store.get_history("P1")) == 12


def test_stable_patient_raises_no_alerts():
    feed("STABLE", "stable")
    assert store.get_alerts("STABLE") == []


def test_worsening_patient_raises_risk_and_trend_alerts():
    feed("BAD", "worsening")
    kinds = {a["kind"] for a in store.get_alerts("BAD")}
    assert {"risk", "trend"} <= kinds


def test_no_alert_spam():
    feed("BAD", "worsening")
    assert len(store.get_alerts("BAD")) < 6


def test_invalid_reading_not_stored():
    res, _ = monitor.process_reading("P2", 250, 97, 20)
    assert res["status"] == "invalid"
    assert store.get_history("P2") == []


def test_triage_ranks_high_risk_first():
    feed("STABLE", "stable")
    feed("BAD", "worsening")
    assert monitor.patient_summary()[0]["Patient"] == "BAD"


def test_acknowledge_alert():
    feed("BAD", "worsening")
    a = store.get_alerts("BAD")[0]
    store.acknowledge(a["id"])
    assert store.open_alert_counts().get("BAD", 0) == len(store.get_alerts("BAD")) - 1
