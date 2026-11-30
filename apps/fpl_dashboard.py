"""FPL dashboard: every analysis page in one app.

    streamlit run apps/fpl_dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="FPL HQ", layout="wide")
page = st.navigation([
    st.Page(HERE / "fixture_run.py", title="Fixture run", icon="📅", default=True),
    st.Page(HERE / "feasible_players.py", title="Feasible players", icon="⏱️"),
])
page.run()
