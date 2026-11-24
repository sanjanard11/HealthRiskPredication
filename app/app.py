import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predict import predict, trend_warning
import monitor
import store
from stream_sim import worsening_patient, scenario

st.set_page_config(page_title="Health Risk Monitoring", page_icon="🩺", layout="wide")
st.title("AI-Based Early Health Risk Monitoring")
st.caption("PRERANA 2026 | Screening prototype, not a certified medical device. "
           "Values are illustrative, not diagnostic thresholds; readings must be "
           "interpreted in clinical context.")

COLORS = {0: "#2e7d32", 1: "#f9a825", 2: "#c62828"}
PIN = os.environ.get("CLINICIAN_PIN", "1234")


def banner(res):
    if res["status"] == "invalid":
        st.error("Invalid input: " + "; ".join(res["errors"]))
        return
    c = COLORS[res["risk_class"]]
    if res.get("safety_override"):
        conf = "escalated by safety rule"
    else:
        conf = f"{res['confidence']:.0%} confidence"
    st.markdown(
        f"<div style='background:{c};color:white;padding:16px;border-radius:8px;"
        f"font-size:22px'><b>{res['risk_label']}</b> ({conf})<br>"
        f"<span style='font-size:16px'>{res['message']}</span></div>",
        unsafe_allow_html=True)
    if res["reasons"]:
        st.write("**Why:** " + ", ".join(res["reasons"]))
    if not res.get("safety_override") and res["confidence"] < 0.6:
        st.caption("Borderline result: confidence is low, please recheck the measurement.")
    st.bar_chart(pd.Series(res["probabilities"]))


def vital_charts(hist):
    df = pd.DataFrame(hist)
    a, b, c = st.columns(3)
    a.caption("Heart rate (bpm)")
    a.line_chart(df["heart_rate"])
    b.caption("SpO2 (%)")
    b.line_chart(df["spo2"])
    c.caption("Temperature (C)")
    c.line_chart(df["temperature"])


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Single reading", "Monitor a patient", "Clinician dashboard",
     "Demo data", "Live simulation"])

# ---------------------------------------------------------------- single reading
with tab1:
    c1, c2 = st.columns(2)
    hr = c1.number_input("Heart rate (bpm)", value=75.0, step=1.0, key="s_hr")
    sp = c2.number_input("SpO2 (%)", value=98.0, step=1.0, key="s_sp")
    tp = c1.number_input("Temperature (C)", value=36.8, step=0.1, key="s_tp")
    age = c2.number_input("Age", value=40, step=1, key="s_age")
    if st.button("Assess risk", key="s_go"):
        banner(predict(hr, sp, tp, age))

# ---------------------------------------------------------------- monitor a patient
with tab2:
    left, right = st.columns([1, 2])
    with left:
        pid = st.text_input("Patient ID", "P001", key="m_pid").strip().upper()
        mh = st.number_input("Heart rate (bpm)", value=75.0, step=1.0, key="m_hr")
        ms = st.number_input("SpO2 (%)", value=98.0, step=1.0, key="m_sp")
        mt = st.number_input("Temperature (C)", value=36.8, step=0.1, key="m_tp")
        ma = st.number_input("Age", value=40, step=1, key="m_age")
        if st.button("Add reading", key="m_go"):
            if not pid:
                st.error("Enter a patient ID.")
            else:
                st.session_state["last"] = (pid,) + monitor.process_reading(pid, mh, ms, mt, ma)
    with right:
        last = st.session_state.get("last")
        if last and last[0] == pid:
            _, res, trend = last
            banner(res)
            if trend:
                st.warning("Trend warning: " + "; ".join(trend))
        hist = store.get_history(pid) if pid else []
        if hist:
            st.write(f"**{len(hist)} readings stored for {pid}**")
            vital_charts(hist)
        else:
            st.info("No readings stored for this patient yet.")

# ---------------------------------------------------------------- clinician dashboard
with tab3:
    if not st.session_state.get("auth"):
        pin = st.text_input("Clinician PIN", type="password", key="pin")
        if st.button("Log in", key="login"):
            if pin == PIN:
                st.session_state["auth"] = True
                st.rerun()
            else:
                st.error("Wrong PIN.")
        st.info("Demo access control only (default PIN 1234). A real system needs "
                "proper authentication and patient consent.")
    else:
        if st.button("Log out", key="logout"):
            st.session_state["auth"] = False
            st.rerun()
        summary = monitor.patient_summary()
        if not summary:
            st.info("No patients yet. Use the Demo data tab to load some.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Patients", len(summary))
            m2.metric("High-risk now", sum(s["_class"] == 2 for s in summary))
            m3.metric("Open alerts", sum(s["Open alerts"] for s in summary))
            st.subheader("Patients ranked by urgency")
            st.dataframe(pd.DataFrame(summary).drop(columns=["_class", "_trend"]),
                         hide_index=True)
            sel = st.selectbox("Open patient", [s["Patient"] for s in summary])
            vital_charts(store.get_history(sel))
            st.subheader(f"Alert history: {sel}")
            for a in store.get_alerts(sel)[:20]:
                cols = st.columns([2, 1, 5, 2])
                cols[0].write(a["ts"])
                cols[1].write(a["level"])
                cols[2].write(a["message"])
                if a["acknowledged"]:
                    cols[3].write("Acknowledged")
                elif cols[3].button("Acknowledge", key=f"ack{a['id']}"):
                    store.acknowledge(a["id"])
                    st.rerun()

# ---------------------------------------------------------------- demo data
with tab4:
    st.write("Loads four synthetic patients with 12 readings each, 10 minutes apart: "
             "stable, steadily worsening, silent low oxygen, and rising fever.")
    if st.button("Load demo patients", key="demo"):
        store.reset()
        base = datetime.now()
        for seed, kind in enumerate(["stable", "worsening", "silent_hypoxia", "fever"], 1):
            readings = scenario(kind, seed=seed)
            for i, r in enumerate(readings):
                ts = (base - timedelta(minutes=10 * (len(readings) - 1 - i))
                      ).isoformat(timespec="seconds")
                monitor.process_reading(kind.upper(), r["heart_rate"], r["spo2"],
                                        r["temperature"], 40, ts)
        st.success("Loaded. Open the Clinician dashboard tab.")
    if st.button("Clear all stored data", key="clear"):
        store.reset()
        st.success("Cleared.")

# ---------------------------------------------------------------- live simulation
with tab5:
    speed = st.slider("Seconds between readings", 0.1, 2.0, 0.5)
    if st.button("Start simulation", key="sim"):
        history, slot, chart = [], st.empty(), st.empty()
        for r in worsening_patient():
            history.append(r)
            with slot.container():
                st.write(f"Reading {len(history)}: HR {r['heart_rate']}, "
                         f"SpO2 {r['spo2']}%, Temp {r['temperature']} C")
                banner(predict(r["heart_rate"], r["spo2"], r["temperature"]))
                trend = trend_warning(history)
                if trend:
                    st.warning("Trend warning: " + "; ".join(trend))
            chart.line_chart(pd.DataFrame(history))
            time.sleep(speed)
