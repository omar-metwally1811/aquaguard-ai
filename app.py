"""
AquaGuard AI - entry point.

Start the app from the project folder:
    .venv/bin/streamlit run app.py

This file only sets up the page config, shared styling and navigation;
each page lives in the pages/ folder.
"""
import streamlit as st

st.set_page_config(page_title="AquaGuard AI", page_icon="💧", layout="wide",
                   initial_sidebar_state="expanded")

from src.ui import DISCLAIMER, inject_css  # noqa: E402  (after set_page_config)

inject_css()

pages = [
    st.Page("pages/0_Home.py", title="Home", icon=":material/home:", default=True),
    st.Page("pages/1_Prediction.py", title="Water Quality Prediction", icon=":material/water_drop:",
            url_path="prediction"),
    st.Page("pages/2_Explainable_AI.py", title="Explainable AI", icon=":material/psychology:",
            url_path="explainable-ai"),
    st.Page("pages/3_Model_Performance.py", title="Model Performance", icon=":material/monitoring:",
            url_path="model-performance"),
    st.Page("pages/4_Dataset_Exploration.py", title="Dataset Exploration", icon=":material/table_chart:",
            url_path="dataset"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### 💧 AquaGuard AI")
    st.caption("Explainable water-potability prediction")
    st.info(DISCLAIMER, icon="⚠️")

nav.run()
