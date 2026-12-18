"""Fixture run planner: which teams to target based on upcoming opponents.

    streamlit run apps/fpl_dashboard.py     (both pages)
    streamlit run apps/fixture_run.py       (this page alone)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dashboard_data import (  # noqa: E402
    ATTACK_POSITIONS,
    DEFENCE_POSITIONS,
    my_player_ids,
    player_data,
    refresh_button,
    run_data,
)
from fpl_hq.gather.my_team import DEFAULT_TEAM_ID  # noqa: E402
from fpl_hq.stats import fixture_run as fr  # noqa: E402
from fpl_hq.stats.feasible_players import assess  # noqa: E402

GOOD, BAD = (23, 154, 99), (207, 74, 53)


TUNER_LABELS = {"decay": "Decay", "home_strength": "Home advantage strength", "venue_weight": "Opponent's own venue weight"}


@st.cache_data(show_spinner="Checking robustness…")
def cached_robustness(matches, upcoming, teams, settings: fr.Settings, vary: tuple[str, ...], samples: int) -> pd.DataFrame:
    return fr.robustness(matches, upcoming, teams, settings, samples=samples, vary=vary)


@st.cache_data(show_spinner=False)
def cached_sweep(matches, upcoming, teams, settings: fr.Settings, tuner: str) -> pd.DataFrame:
    return fr.one_at_a_time(matches, upcoming, teams, settings, tuner)


def rank_range(best: int, worst: int) -> str:
    return str(best) if best == worst else f"{best}–{worst}"


def cell_score(cell: list[tuple], side: str, combined: bool) -> float:
    """Colour score for one gameweek cell, around 1.00 = average.

    Ease as is; combined values relative to the league average team (goals for
    attackers, expected conceded for defenders, so higher is better either way).
    """
    if not cell:
        return float("nan")
    if not combined:
        index = 2 if side == "att" else 3
        return sum(c[index] for c in cell) / len(cell)
    if side == "att":
        return sum(c[4] for c in cell) / len(cell) / LEAGUE_AVERAGE
    conceded = sum(-math.log(c[5]) for c in cell) / len(cell)
    return LEAGUE_AVERAGE / conceded


def tint(ease: float) -> str:
    """Green for easy fixtures, red for hard; 1.00 is neutral."""
    if ease is None or (isinstance(ease, float) and math.isnan(ease)):
        return "color: gray"
    strength = max(-1.0, min(1.0, math.log(ease) / 0.45))
    red, green, blue = GOOD if strength >= 0 else BAD
    return f"background-color: rgba({red},{green},{blue},{abs(strength) * 0.65:.2f})"


st.set_page_config(page_title="Fixture run", layout="wide")
st.title("Fixture run")
st.caption(
    "Which teams to buy from, based on how weak their upcoming opponents are. "
    "Ease 1.00 = an average fixture; above 1 is easier. Double gameweeks count twice, blanks zero."
)

data = run_data()
with st.sidebar:
    st.header("Fixture run")
    remaining = sorted(data["upcoming"]["gw"].unique())
    start = st.selectbox("Start gameweek", remaining, index=remaining.index(data["next_gw"]) if data["next_gw"] in remaining else 0)
    window = st.slider("Window (gameweeks)", 1, 10, fr.DEFAULT_WINDOW)
    decay = st.slider("Decay per gameweek", 0.5, 1.0, fr.DEFAULT_DECAY, step=0.05,
                      help="Below 1 weights nearer fixtures more.")
    metric = st.radio("Rate teams by", ["xg", "goals"], format_func={"xg": "xG", "goals": "Goals"}.get, horizontal=True,
                      help="Backtest: xG beats goals, mainly for rating defences.")
    lookback = st.select_slider(
        "Form lookback (gameweeks)", [3, 4, 5, 6, 8, 10, 13, 15, "Season"], value=fr.DEFAULT_LOOKBACK or "Season",
        help="Rate teams on only their last N played gameweeks. Backtest (2018-19 to 2025-26, 3–15 GW lookbacks): "
             "the whole season predicts best for every view; shorter lookbacks are steadily worse.",
    )
    home_strength = st.slider("Home advantage strength", 0.0, 2.0, fr.DEFAULT_HOME_STRENGTH, step=0.1,
                              help="1 = as measured this season, 0 = ignore venue.")
    venue_weight = st.slider("Weight on opponent's own home/away record", 0.0, 1.0, fr.DEFAULT_VENUE_WEIGHT, step=0.05,
                             help="Backtest best: 0–0.2. Higher overfits.")
    combined = st.radio(
        "Rank by", [True, False], horizontal=True,
        format_func={True: "Opponents + own team", False: "Opponents only"}.get,
        help="Opponents only = ease. Opponents + own team = expected goals (attackers) or clean sheet "
             "chance (defenders): an easy run is worth less to a team that can't score or leaks goals anyway.",
    )
    st.header("Robustness")
    vary = st.multiselect(
        "Tuners to vary", list(fr.UNCERTAIN_RANGES), default=list(fr.UNCERTAIN_RANGES), format_func=TUNER_LABELS.get,
        help="Sampled at random across: " + "; ".join(
            f"{TUNER_LABELS[name].lower()} {low}–{high}" for name, (low, high) in fr.UNCERTAIN_RANGES.items()),
    )
    samples = st.select_slider(
        "Samples", [100, 300, 1000, 3000, 10000], value=300,
        help="More samples = steadier percentages, slower first load (about 3 ms each, then cached). "
             "Worst-case margin of error on a %: ±10 at 100, ±6 at 300, ±3 at 1000, ±2 at 3000, ±1 at 10000.",
    )
    team_id = st.number_input("FPL team ID", value=DEFAULT_TEAM_ID, step=1)
refresh_button()

settings = fr.Settings(int(start), window, decay, metric, home_strength, venue_weight, combined,
                       lookback=None if lookback == "Season" else lookback)
table, gameweeks = fr.fixture_run(data["matches"], data["upcoming"], data["teams"], settings)
LEAGUE_AVERAGE = table["own_attack"].mean()  # average team's xG (or goals) per match
robust = cached_robustness(data["matches"], data["upcoming"], data["teams"], settings, tuple(vary), samples) if vary else None

matches, players = player_data()
assessed = assess(matches, players)
assessed["mine"] = assessed["player_id"].isin(my_player_ids(int(team_id)))
feasible = assessed[assessed["feasible"]]

unit = "xG" if metric == "xg" else "goals"
tabs = st.tabs(["Attackers (MID/FWD)", "Defenders & GK"])
for tab, side in zip(tabs, ("att", "def")):
    positions = ATTACK_POSITIONS if side == "att" else DEFENCE_POSITIONS
    own_column, own_label = ("own_attack", f"own {unit}/match") if side == "att" else ("own_conceded", f"own {unit} against")
    with tab:
        if side == "att":
            st.caption(
                f"Ranked by expected {unit} per match = own {unit}/match × ease (how much the opponents concede)."
                if combined else
                f"Ranked by how many {unit} the opponents concede. Low own {unit} means the team may not cash in."
            )
        else:
            st.caption(
                f"Ranked by clean sheet chance, from expected {unit} conceded = own {unit} against ÷ ease "
                "(how little the opponents create)."
                if combined else
                f"Ranked by how few {unit} the opponents create. High own {unit} against means clean sheets are unlikely anyway."
            )
        rank_column = fr.RANK_COLUMNS[combined][side]
        ranked = table.sort_values(rank_column, ascending=False).reset_index(drop=True)
        feasible_counts = feasible[feasible["position"].isin(positions)].groupby("team").size()

        display = pd.DataFrame({
            "team": ranked["team_name"],
            "ease": ranked[side].round(2),
            own_label: ranked[own_column].round(2),
            "feasible": ranked["team"].map(feasible_counts).fillna(0).astype(int),
        })
        if side == "att":
            display.insert(3, f"exp {unit}", ranked["goals"].round(2))
        else:
            display.insert(3, f"exp {unit} against", ranked["conceded"].round(2))
            display.insert(4, "clean sheet", ranked["cs"] * 100)
        # What the table (and the robustness ranks) are sorted on, for labels and column placement.
        rank_label = {"att": "ease", "def": "ease"} if not combined else {"att": f"exp {unit}", "def": "clean sheet"}
        if robust is not None:
            stats = robust.loc[ranked["team"]].reset_index(drop=True)
            after = display.columns.get_loc(rank_label[side]) + 1
            display.insert(after, "#1", stats[f"{side}_top1"] * 100)
            display.insert(after + 1, "top 3", stats[f"{side}_top3"] * 100)
            display.insert(after + 2, "rank range", [rank_range(b, w) for b, w in zip(stats[f"{side}_best"], stats[f"{side}_worst"])])
        ease_values = pd.DataFrame(index=display.index)
        for gw in gameweeks:
            cells = ranked[f"GW{gw}"]
            display[f"GW{gw}"] = cells.apply(
                lambda cell: " + ".join(f"{opp} ({'H' if home else 'a'})" for opp, home, *_ in cell) or "blank"
            )
            ease_values[f"GW{gw}"] = cells.apply(lambda cell: cell_score(cell, side, combined))

        styler = display.style.format({column: "{:.2f}" for column in display.columns if column.startswith(("ease", "own", "exp"))})
        styler = styler.apply(lambda column: ease_values[column.name].map(tint), subset=[f"GW{gw}" for gw in gameweeks])
        styler = styler.apply(lambda column: column.map(tint), subset=["ease"])
        st.dataframe(styler, hide_index=True, width="stretch", height=35 * 21 + 3,
                     column_config={
                         "feasible": st.column_config.NumberColumn(
                             help=f"Feasible {'/'.join(positions)} on this team (default minutes rule)"),
                         "#1": st.column_config.ProgressColumn(
                             format="%.0f%%", min_value=0, max_value=100,
                             help=f"Share of robustness samples where this team ranks first on {rank_label[side]}"),
                         "top 3": st.column_config.ProgressColumn(
                             format="%.0f%%", min_value=0, max_value=100,
                             help=f"Share of robustness samples where this team ranks in the top 3 on {rank_label[side]}"),
                         "rank range": st.column_config.TextColumn(
                             help=f"Best and worst rank on {rank_label[side]} across the robustness samples"),
                         "clean sheet": st.column_config.NumberColumn(
                             format="%.0f%%", help="Average clean sheet chance per match (Poisson on expected conceded)"),
                     })

        if vary:
            with st.expander("Which tuner moves the table? (one at a time, others at your settings)"):
                top_teams = list(ranked["team"][:6])
                for column, tuner in zip(st.columns(len(vary)), vary):
                    sweep = cached_sweep(data["matches"], data["upcoming"], data["teams"], settings, tuner)
                    sweep = sweep[(sweep["side"] == side) & sweep["team"].isin(top_teams)]
                    chart = alt.Chart(sweep, title=TUNER_LABELS[tuner]).mark_line(point=True).encode(
                        x=alt.X("value:Q", title=None),
                        y=alt.Y("rank:Q", scale=alt.Scale(reverse=True, domain=[1, 20]), title="rank"),
                        color=alt.Color("team:N", sort=top_teams, title=None),
                        tooltip=["team", "value", "rank"],
                    ).properties(height=220)
                    column.altair_chart(chart, width="stretch")

        # Keyed on the settings, so any change to the table resets the pick to its new top 3.
        selected = st.multiselect("Feasible players for teams", ranked["team_name"],
                                  default=list(ranked["team_name"][:3]), key=f"team_{side}_{settings}")
        squad = feasible[feasible["team_name"].isin(selected) & feasible["position"].isin(positions)]
        squad = squad.assign(mine=squad["mine"].map({True: "⭐", False: ""}))
        st.dataframe(
            squad[["mine", "player", "team", "position", "price", "total_points", "m1", "m2", "m3", "m4", "m5", "news"]],
            hide_index=True, width="stretch",
            column_config={"mine": st.column_config.TextColumn("", width="small"),
                           "price": st.column_config.NumberColumn(format="£%.1fm"),
                           "total_points": st.column_config.NumberColumn("pts")},
        )

st.caption(
    f"Robustness: the table is re-run {samples:,} times with the chosen tuners sampled at random across plausible ranges; "
    "start, window and metric stay fixed because they are the question being asked. A team at #1 in nearly every "
    "sample is clearly best; a wide rank range means its place depends on the settings. "
    "Model: each team's attack and defence rated on season averages, adjusted for home/away. "
    "Combined-view backtest (2018-19 to 2025-26, 5-GW windows): ranking teams by own × opponents correlates "
    "with actual goals and clean sheets far better than opponents alone (rank correlation 0.46 vs 0.12 for attackers, "
    "0.35 vs 0.13 for defenders, xG 2023-24 on) and beats own strength alone in about 60–70% of windows. "
    "Weighting fixtures more or less than 1:1 with own strength made no reliable difference. "
    f"Ratings from {len(data['matches']) // 2} matches this season. Backtest 2016-17 to 2025-26: season-long "
    "ratings beat short form windows and lose little accuracy over 10 gameweeks, so window and decay are planning choices."
)
