from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Normal", "Caution", "High-Risk"]
LIMITS = {"heart_rate": (30, 220), "spo2": (70, 100),
          "temperature": (34, 42), "age": (0, 110)}

_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(ROOT / "models" / "risk_model.pkl")
    return _bundle


def validate(hr, spo2, temp, age=40):
    """Return a list of problems. An empty list means the input is valid."""
    errors = []
    vals = {"heart_rate": hr, "spo2": spo2, "temperature": temp, "age": age}
    for k, v in vals.items():
        lo, hi = LIMITS[k]
        if v is None or pd.isna(v):
            errors.append(f"{k} is missing")
        elif not lo <= v <= hi:
            errors.append(f"{k}={v} is outside the possible range {lo} to {hi}")
    return errors


def explain(hr, spo2, temp):
    """Plain-language reasons for the warning."""
    reasons = []
    if hr > 120: reasons.append(f"very high heart rate ({hr:.0f} bpm)")
    elif hr > 100: reasons.append(f"raised heart rate ({hr:.0f} bpm)")
    if hr < 50: reasons.append(f"very low heart rate ({hr:.0f} bpm)")
    elif hr < 60: reasons.append(f"low heart rate ({hr:.0f} bpm)")
    if spo2 < 90: reasons.append(f"critically low SpO2 ({spo2:.0f}%)")
    elif spo2 < 95: reasons.append(f"low SpO2 ({spo2:.0f}%)")
    if temp >= 38: reasons.append(f"fever ({temp:.1f} C)")
    elif temp > 37.2: reasons.append(f"mildly raised temperature ({temp:.1f} C)")
    if temp < 35: reasons.append(f"low body temperature ({temp:.1f} C)")
    return reasons


MESSAGES = {
    0: "Vitals look normal. No action needed.",
    1: "Caution: some readings are outside the normal range. Recheck in 10 minutes.",
    2: "HIGH RISK: seek medical attention immediately.",
}

def rule_floor(hr, spo2, temp):
    """Hard clinical limits. Returns 2 (High-Risk) if any is crossed, else 0."""
    if hr < 50 or hr > 120 or spo2 < 90 or temp >= 38 or temp < 35:
        return 2
    return 0

def predict(heart_rate, spo2, temperature, age=40):
    errors = validate(heart_rate, spo2, temperature, age)
    if errors:
        return {"status": "invalid", "errors": errors,
                "message": "Input rejected as a possible sensor or entry error."}

    b = _load()
    X = pd.DataFrame([[heart_rate, spo2, temperature, age]], columns=b["features"])
    proba = b["model"].predict_proba(X)[0]
    cls = int(proba.argmax())
    floor = rule_floor(heart_rate, spo2, temperature)
    override = floor > cls
    if override:
        cls = floor
    return {
        "status": "ok",
        "risk_class": cls,
        "risk_label": NAMES[cls],
        "confidence": float(proba[cls]),
        "probabilities": {n: float(p) for n, p in zip(NAMES, proba)},
        "reasons": explain(heart_rate, spo2, temperature),
        "message": MESSAGES[cls],
        "safety_override": override,
    }


def _change(values):
    """Total change over the window, from a straight-line fit (robust to noise)."""
    x = np.arange(len(values))
    return float(np.polyfit(x, values, 1)[0] * (len(values) - 1))


def trend_warning(history, window=6):
    """history: list of dicts with heart_rate, spo2, temperature (oldest first).
    Flags a steady deterioration before the latest reading becomes High-Risk."""
    if len(history) < window:
        return None
    last = history[-window:]
    alerts = []
    d = _change([h["spo2"] for h in last])
    if d <= -2:
        alerts.append(f"SpO2 trending down ({-d:.1f} points over last {window} readings)")
    d = _change([h["heart_rate"] for h in last])
    if d >= 12:
        alerts.append(f"Heart rate trending up (+{d:.0f} bpm over last {window} readings)")
    d = _change([h["temperature"] for h in last])
    if d >= 0.5:
        alerts.append(f"Temperature trending up (+{d:.1f} C over last {window} readings)")
    return alerts or None
