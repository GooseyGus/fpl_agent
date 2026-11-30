"""Cached data shared by the dashboard pages, so switching pages doesn't refetch."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpl_hq.gather.my_team import fetch_my_squad  # noqa: E402
from fpl_hq.stats import feasible_players, fixture_run  # noqa: E402
from fpl_hq.stats.fpl_data import load_all  # noqa: E402

ATTACK_POSITIONS = ["MID", "FWD"]
DEFENCE_POSITIONS = ["GKP", "DEF"]


@st.cache_data(ttl=15 * 60, show_spinner="Fetching FPL data…")
def raw_data() -> dict[str, Any]:
    return load_all()


def player_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return feasible_players.load_data(raw_data())


def run_data() -> dict[str, Any]:
    return fixture_run.load_data(raw_data())


@st.cache_data(ttl=60 * 60, show_spinner="Fetching your squad…")
def my_player_ids(team_id: int) -> set[int]:
    try:
        return set(fetch_my_squad(team_id).player_ids)
    except Exception:  # noqa: BLE001 - a bad team ID shouldn't break the page
        return set()


def default_run() -> pd.DataFrame:
    """Fixture run ease per team with default settings from the next gameweek."""
    data = run_data()
    table, _ = fixture_run.fixture_run(
        data["matches"], data["upcoming"], data["teams"], fixture_run.Settings(start=data["next_gw"])
    )
    return table


def player_run_ease(players: pd.DataFrame, run: pd.DataFrame) -> pd.Series:
    """Each player's team run ease: attacker ease for MID/FWD, defender ease for GKP/DEF."""
    by_team = run.set_index("team")
    attack = players["team"].map(by_team["att"])
    defence = players["team"].map(by_team["def"])
    return attack.where(players["position"].isin(ATTACK_POSITIONS), defence)


def refresh_button() -> None:
    if st.sidebar.button("Refresh FPL data"):
        st.cache_data.clear()
