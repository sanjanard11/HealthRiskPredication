from predict import predict, trend_warning
import store


def process_reading(patient_id, hr, spo2, temp, age=40, ts=None):
    """Predict, store the reading, and raise alerts only when something NEW happens
    (risk level goes up, or a trend warning starts). Returns (result, trend_list)."""
    res = predict(hr, spo2, temp, age)
    if res["status"] != "ok":
        return res, None

    history = store.get_history(patient_id)
    prev = history[-1] if history else None
    store.add_reading(patient_id, hr, spo2, temp, age, res, ts)

    history.append({"heart_rate": hr, "spo2": spo2, "temperature": temp})
    trend = trend_warning(history)
    prev_trend = trend_warning(history[:-1])

    if res["risk_class"] >= 1 and (prev is None or res["risk_class"] > prev["risk_class"]):
        why = ", ".join(res["reasons"]) or "combined pattern"
        store.add_alert(patient_id, "risk", res["risk_label"], f"{res['message']} ({why})", ts)
    if trend and not prev_trend:
        store.add_alert(patient_id, "trend", "Trend", "; ".join(trend), ts)
    return res, trend


def patient_summary():
    """One row per patient, ranked for triage: High-Risk first, then trend-flagged."""
    counts = store.open_alert_counts()
    names = {0: "Normal", 1: "Caution", 2: "HIGH-RISK"}
    rows = []
    for r in store.list_patients():
        tr = trend_warning(store.get_history(r["patient_id"]))
        rows.append({
            "Patient": r["patient_id"], "Status": names[r["risk_class"]],
            "Last reading": r["ts"], "HR": r["heart_rate"], "SpO2": r["spo2"],
            "Temp": r["temperature"], "Trend": "; ".join(tr) if tr else "-",
            "Open alerts": counts.get(r["patient_id"], 0),
            "_class": r["risk_class"], "_trend": 1 if tr else 0,
        })
    rows.sort(key=lambda d: (-d["_class"], -d["_trend"], -d["Open alerts"]))
    return rows
