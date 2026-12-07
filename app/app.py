"""Retail Cross-Sell Intelligence — Streamlit application entry point.

    streamlit run app/app.py                  (local, reads ./lakehouse)
    Databricks Apps: see app/app.yaml and docs/deployment_guide.md
"""
import streamlit as st

st.set_page_config(page_title="Retail Cross-Sell Intelligence", layout="wide", initial_sidebar_state="expanded")

from components.ui import DISCLAIMER, apply_theme  # noqa: E402
from services.data import get_cfg  # noqa: E402

apply_theme()

pages = {
    "Overview": [
        st.Page("views/1_executive_overview.py", title="Executive Overview", default=True),
    ],
    "Data": [
        st.Page("views/2_data_explorer.py", title="Data Explorer & Assessment"),
        st.Page("views/3_customer_product_intelligence.py", title="Customer & Product Intelligence"),
    ],
    "Machine Learning": [
        st.Page("views/4_ml_experimentation.py", title="ML Experimentation & Evaluation"),
        st.Page("views/5_recommendation_studio.py", title="Recommendation Studio"),
    ],
    "Operate": [
        st.Page("views/6_business_activation.py", title="Business Activation"),
        st.Page("views/7_monitoring.py", title="Monitoring & Observability"),
        st.Page("views/8_architecture.py", title="Architecture & How It Works"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("**Retail Cross-Sell Intelligence**")
    st.caption("From Retail Data to Personalized Business Actions")
    cfg = get_cfg()
    st.caption(f"Environment: `{cfg.environment}` · Catalog: `{cfg.get('storage.catalog')}`")
    st.divider()
    st.caption(DISCLAIMER)

nav.run()
