import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent.sentinel import run
from src.preprocessing.features import FIELDS

load_dotenv()
st.set_page_config(page_title="SentinelX | Machine health", layout="wide")
st.markdown("""<div style="background:#102739;border-left:6px solid #18c3ad;
padding:24px 32px;border-radius:10px;color:white">
<small style="letter-spacing:3px;color:#71e1d0">SENTINELX / MAINTENANCE INTELLIGENCE</small>
<h1 style="color:white;padding:8px 0">Machine health</h1>
Review sensor risk, technician observations and inspection references.</div>""",
            unsafe_allow_html=True)
st.caption("Trained on synthetic AI4I data • No real factory validation • Never use for operational clearance")

with st.sidebar:
    st.header("Report settings")
    guidance = st.checkbox("Include inspection guidance", True)
    semantic = st.checkbox("MiniLM + FAISS search", disabled=not guidance)
    key = bool(os.getenv("OPENAI_API_KEY"))
    generate = st.checkbox("Summarize evidence with OpenAI", disabled=not (key and guidance))
    st.caption("Only retrieved public excerpts go to OpenAI." if key else
               "Local mode active. Add OPENAI_API_KEY to enable summaries.")
    st.caption("First use of voice or semantic search downloads model weights.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("01  /  Sensor snapshot")
    enabled = st.checkbox("Include prediction", True)
    sensors = {"Type": st.selectbox("Product grade", ["L", "M", "H"], disabled=not enabled)}
    cols = st.columns(2)
    for i, (label, default) in enumerate(zip(FIELDS, [300., 310., 1500., 40., 90.])):
        sensors[label] = cols[i % 2].number_input(label, min_value=0., value=default,
                                                disabled=not enabled)
with right:
    st.subheader("02  /  Technician report")
    upload = st.file_uploader("English recording · up to 60 seconds", ["wav", "flac", "mp3"])
    note = st.text_area("Equipment context or typed report",
                        placeholder="Machine M-42 has a worn crane drum.", height=120)
    st.caption("References cover crane drums, sheaves, chains and portable electrical cords or plugs.")

if st.button("Generate health report", type="primary"):
    if not (enabled or upload or note.strip()):
        st.session_state.pop("report", None)
        st.warning("Supply sensors, audio or a note.")
    else:
        with st.spinner("Reviewing inputs…"):
            st.session_state.report = run(sensors if enabled else None,
                                          upload.getvalue() if upload else b"",
                                          note, guidance, semantic, generate)

if "report" in st.session_state:
    r = st.session_state.report
    st.divider()
    st.header("Last generated report")
    for error in r["errors"]:
        st.error(error)
    if "diagnosis" in r:
        d = r["diagnosis"]
        a, b = st.columns([1, 2])
        a.metric("Failure classification", "Flagged" if d["failure"] else "Below threshold")
        a.metric("Failure probability", f"{d['probability']:.2%}")
        a.caption("Uncalibrated XGBoost score • 50% threshold")
        b.write("Top SHAP contributions · positive values increase log-odds")
        chart = pd.Series(d["shap_log_odds"]).head(6).rename("Impact")
        b.bar_chart(chart, horizontal=True, color="#119989", height=245)
        with st.expander("Scored inputs"):
            st.json(r["sensors"])
    if "technician" in r:
        st.subheader("Technician observations")
        st.json(r["technician"])
    if "maintenance" in r:
        m = r["maintenance"]
        st.subheader("Maintenance review")
        st.caption(m["retrieval"] + (" · AI summary" if m["generated"] else " · Local guidance"))
        st.write(m["advice"])
        for item in m["evidence"]:
            st.markdown(f"[OSHA {item['section']}]({item['url']}) — {item['text']}")
    st.download_button("Download JSON report", json.dumps(r, indent=2),
                       "sentinelx.json", "application/json")
