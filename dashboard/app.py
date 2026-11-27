"""Dashboard entry point. Run: streamlit run dashboard/app.py"""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Adaptive NLP Monitoring", page_icon="📊", layout="wide")

# Enhance UI Visibility
st.markdown("""
<style>
    /* Make all standard text larger */
    html, body, [class*="css"] {
        font-size: 18px !important;
    }
    
    /* Make headers pop */
    h1 {
        color: #1E3A8A !important;
        font-weight: 800 !important;
        font-size: 3rem !important;
    }
    h2 {
        color: #2563EB !important;
        font-weight: 700 !important;
        font-size: 2rem !important;
    }
    
    /* Enhance buttons */
    .stButton>button {
        background-color: #2563EB !important;
        color: white !important;
        font-weight: bold !important;
        font-size: 1.2rem !important;
        padding: 0.5rem 1rem !important;
        border-radius: 8px !important;
        border: none !important;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #1E3A8A !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
    }
    
    /* Enhance metric cards */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important;
        font-weight: 900 !important;
        color: #0F172A !important;
    }
    
    /* Make dataframes more legible */
    .stDataFrame {
        font-size: 16px !important;
    }
</style>
""", unsafe_allow_html=True)

nav = st.navigation(
    [
        st.Page(HERE / "views" / "analyze.py", title="Analyze Video", icon="🔎", default=True),
        st.Page(
            HERE / "views" / "monitoring.py",
            title="MLOps Monitoring",
            icon="📈",
            url_path="monitoring",
        ),
        st.Page(
            HERE / "views" / "registry.py", title="Model Registry", icon="🗂️", url_path="registry"
        ),
    ]
)
nav.run()
