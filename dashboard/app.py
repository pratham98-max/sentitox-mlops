"""SentiTox website shell. Run: streamlit run dashboard/app.py"""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
st.set_page_config(
    page_title="SentiTox | Adaptive Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    "<style>" + (HERE / "style.css").read_text(encoding="utf-8") + "</style>",
    unsafe_allow_html=True,
)
pages = [
    st.Page(HERE / "views/analyze.py", title="Analyze Video", default=True),
    st.Page(HERE / "views/monitoring.py", title="MLOps Monitoring", url_path="monitoring"),
    st.Page(HERE / "views/registry.py", title="Model Registry", url_path="registry"),
]
nav = st.navigation(pages, position="hidden")
with st.container(key="website_nav"):
    brand, a, b, c = st.columns([2.2, 1, 1.25, 1])
    brand.markdown(
        '<div class="brand">◈ &nbsp; SENTITOX<span>ADAPTIVE INTELLIGENCE</span></div>',
        unsafe_allow_html=True,
    )
    for col, page in zip((a, b, c), pages, strict=False):
        col.page_link(page, label=page.title)
nav.run()
