import sys
import time
from pathlib import Path
import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predict import predict, trend_warning
from stream_sim import worsening_patient

st.set_page_config(page_title="Health Risk Early Warning", page_icon="🩺")
st.title("AI-Based Early Health Risk Warning")
st.caption("PRERANA 2026 | Screening prototype, not a certified medical device.")

COLORS = {0: "#2e7d32", 1: "#f9a825", 2: "#c62828"}


def banner(res):
    if res["status"] == "invalid":
        st.error("Invalid input: " + "; ".join(res["errors"]))
        return
    c = COLORS[res["risk_class"]]
    st.markdown(
        f"<div style='background:{c};color:white;padding:16px;border-radius:8px;"
        f"font-size:22px'><b>{res['risk_label']}</b> "
        f"({res['confidence']:.0%} confidence)<br>"
        f"<span style='font-size:16px'>{res['message']}</span></div>",
        unsafe_allow_html=True)
    if res["reasons"]:
        st.write("**Why:** " + ", ".join(res["reasons"]))
    st.bar_chart(pd.Series(res["probabilities"]))


tab1, tab2 = st.tabs(["Single reading", "Simulated patient stream"])

with tab1:
    c1, c2 = st.columns(2)
    hr = c1.number_input("Heart rate (bpm)", value=75.0, step=1.0)
    sp = c2.number_input("SpO2 (%)", value=98.0, step=1.0)
    tp = c1.number_input("Temperature (C)", value=36.8, step=0.1)
    age = c2.number_input("Age", value=40, step=1)
    if st.button("Assess risk"):
        banner(predict(hr, sp, tp, age))

with tab2:
    speed = st.slider("Seconds between readings", 0.1, 2.0, 0.5)
    if st.button("Start simulation"):
        history, slot, chart = [], st.empty(), st.empty()
        for r in worsening_patient():
            history.append(r)
            with slot.container():
                st.write(f"Reading {len(history)}: HR {r['heart_rate']}, "
                         f"SpO2 {r['spo2']}%, Temp {r['temperature']} C")
                banner(predict(**r))
                trend = trend_warning(history)
                if trend:
                    st.warning("Trend warning: " + "; ".join(trend))
            chart.line_chart(pd.DataFrame(history))
            time.sleep(speed)
