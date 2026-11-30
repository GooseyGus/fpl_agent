"""Feasible players dashboard: who reliably plays long minutes.

    streamlit run apps/fpl_dashboard.py       (both pages)
    streamlit run apps/feasible_players.py    (this page alone)
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# Launched via `streamlit run`, so put the repo root and apps/ on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dashboard_data import default_run, my_player_ids, player_data, player_run_ease, refresh_button  # noqa: E402
from fpl_hq.gather.my_team import DEFAULT_TEAM_ID  # noqa: E402
from fpl_hq.stats.feasible_players import (  # noqa: E402
    DEFAULT_MIN_MINUTES,
    DEFAULT_SHORT_ALLOWED,
    DEFAULT_SHORT_FLOOR,
    DEFAULT_WINDOW,
    POSITIONS,
    assess,
)

STATUS_LABELS = {"a": "", "d": "⚠️ doubtful", "i": "🚑 injured", "s": "🟥 suspended", "u": "unavailable", "n": "unavailable"}


st.set_page_config(page_title="Feasible players", layout="wide")
st.title("Feasible players")

with st.sidebar:
    st.header("Minutes rule")
    window = st.slider("Look back (matches)", 3, 10, DEFAULT_WINDOW)
    min_minutes = st.slider("Minutes per match", 45, 90, DEFAULT_MIN_MINUTES, step=5)
    short_allowed = st.slider("Short matches allowed", 0, window, min(DEFAULT_SHORT_ALLOWED, window),
                              help="Matches below the minutes target that are still forgiven.")
    short_floor = st.slider("…but a short match needs at least", 0, min_minutes, min(DEFAULT_SHORT_FLOOR, min_minutes),
                            step=5, disabled=short_allowed == 0,
                            help="Stops a 20-minute cameo counting as a forgivable short match.")
    st.header("My team")
    team_id = st.number_input("FPL team ID", value=DEFAULT_TEAM_ID, step=1)
refresh_button()

matches, players = player_data()
table = assess(matches, players, window, min_minutes, short_allowed, short_floor)
table["run"] = player_run_ease(table, default_run())
mine = my_player_ids(int(team_id))
table.insert(0, "mine", table["player_id"].isin(mine).map({True: "⭐", False: ""}))
table["flag"] = table["status"].map(STATUS_LABELS).fillna("")

latest = matches.sort_values("kickoff_time").iloc[-1]
latest_time = datetime.fromisoformat(latest["kickoff_time"].replace("Z", "+00:00"))
rule = f"at least **{min_minutes} min** in each of their last **{window} matches**"
if short_allowed:
    rule += f", forgiving up to **{short_allowed}** short match(es) of **{short_floor}+ min**"
st.caption(
    f"Feasible = {rule}. Minute columns run oldest (m1) to most recent. "
    f"Data includes matches up to GW{latest['gameweek']} (latest kick-off {latest_time:%a %d %b %H:%M} UTC). "
    "**run** = the team's fixture ease over the next 5 gameweeks (attacker view for MID/FWD, defender view for GKP/DEF; "
    "1.00 is average). Click a column header to sort by it."
)

filters = st.columns([2, 2, 2, 1])
search = filters[0].text_input("Search player", placeholder="e.g. Saka")
teams = filters[1].multiselect("Team", sorted(table["team_name"].unique()), placeholder="All teams")
positions = filters[2].multiselect("Position", list(POSITIONS.values()), default=["DEF", "MID", "FWD"])
only_mine = filters[3].toggle("Only my team")

view = table[table["position"].isin(positions)]
if search:
    view = view[view["player"].str.contains(search, case=False, regex=False)]
if teams:
    view = view[view["team_name"].isin(teams)]
if only_mine:
    view = view[view["mine"] != ""]

feasible, not_feasible = view[view["feasible"]], view[~view["feasible"]]
counts = feasible["position"].value_counts()
metrics = st.columns(5)
metrics[0].metric("Feasible", len(feasible))
for column, position in zip(metrics[1:], POSITIONS.values()):
    column.metric(position, int(counts.get(position, 0)))

minute_columns = [f"m{index + 1}" for index in range(window)]
shown = ["mine", "player", "team", "position", "price", "total_points", "run", *minute_columns, "avg_minutes", "flag", "news"]
config = {
    "mine": st.column_config.TextColumn("", width="small"),
    "price": st.column_config.NumberColumn(format="£%.1fm"),
    "total_points": st.column_config.NumberColumn("pts"),
    "avg_minutes": st.column_config.NumberColumn("avg", format="%.0f"),
    "run": st.column_config.NumberColumn(format="%.2f", help="Fixture ease over the next 5 gameweeks"),
}

st.subheader(f"Feasible ({len(feasible)})")
st.dataframe(feasible[shown], hide_index=True, width="stretch", column_config=config)

st.subheader(f"Not feasible ({len(not_feasible)})")
st.dataframe(not_feasible[shown], hide_index=True, width="stretch", column_config=config)
