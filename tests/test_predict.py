import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predict import predict, trend_warning
from stream_sim import worsening_patient


def test_normal():
    assert predict(75, 98, 36.8)["risk_label"] == "Normal"


def test_caution():
    assert predict(110, 93, 37.5)["risk_label"] in ("Caution", "High-Risk")


def test_high_risk():
    assert predict(130, 88, 38.5)["risk_label"] == "High-Risk"


def test_bradycardia_flagged():
    assert predict(45, 97, 36.5)["risk_label"] != "Normal"


def test_single_parameter_low_spo2():
    assert predict(75, 85, 36.7)["risk_label"] != "Normal"


def test_invalid_input_rejected():
    assert predict(250, 97, 20)["status"] == "invalid"


def test_missing_input_rejected():
    assert predict(None, 97, 36.8)["status"] == "invalid"


def test_reproducible():
    assert predict(110, 93, 37.5) == predict(110, 93, 37.5)


def test_noise_stability():
    base = predict(75, 98, 36.8)["risk_label"]
    same = sum(predict(75 + d, 98, 36.8)["risk_label"] == base for d in (-2, -1, 1, 2))
    assert same >= 3


def test_stream_escalates():
    labels = [predict(**r)["risk_class"] for r in worsening_patient()]
    assert labels[0] == 0 and labels[-1] == 2
    assert labels[-1] >= labels[len(labels) // 2]


def test_trend_warns_before_high_risk():
    s = worsening_patient()
    first_trend = next(i for i in range(len(s)) if trend_warning(s[:i + 1]))
    first_high = next(i for i, r in enumerate(s) if predict(**r)["risk_class"] == 2)
    assert first_trend < first_high


def test_no_trend_alert_for_stable_patient():
    stable = [{"heart_rate": 76 + (i % 3), "spo2": 98, "temperature": 36.7}
              for i in range(12)]
    assert trend_warning(stable) is None
