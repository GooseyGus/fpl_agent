"""Feasible players: who reliably plays long minutes.

Method 1: a player is feasible when, across their last `window` finished matches,
they played at least `min_minutes` in all of them, except for up to `short_allowed`
"short" matches that still reached `short_floor` minutes. With the defaults
(5 matches, 75 minutes, 1 short match allowed down to 60) an 83, 72, 90, 85, 81 run
passes, but a single 45 or two 70s does not.

Matches are counted per fixture, not per gameweek. A player's matches are the
fixtures listed for them in the FPL `event/{gw}/live` endpoint, so blank gameweeks
are skipped, both legs of a double gameweek count, and a mid-season transfer
carries over. Matches finished in a gameweek still in progress are included.

    python -m fpl_hq.stats.feasible_players [--window 5] [--min-minutes 75] [--short-allowed 1] [--short-floor 60]
"""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from fpl_hq.stats.fpl_data import load_all

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

DEFAULT_WINDOW = 5
DEFAULT_MIN_MINUTES = 75
DEFAULT_SHORT_ALLOWED = 1
DEFAULT_SHORT_FLOOR = 60


def load_players(bootstrap: dict[str, Any]) -> pd.DataFrame:
    """One row per player with the fields the dashboard shows."""
    teams = {team["id"]: team for team in bootstrap["teams"]}
    rows = [
        {
            "player_id": element["id"],
            "player": element["web_name"],
            "team": teams[element["team"]]["short_name"],
            "team_name": teams[element["team"]]["name"],
            "position": POSITIONS[element["element_type"]],
            "price": element["now_cost"] / 10,
            "total_points": element["total_points"],
            "status": element["status"],
            "news": element["news"],
            "chance_next": element["chance_of_playing_next_round"],
        }
        for element in bootstrap["elements"]
    ]
    return pd.DataFrame(rows)


def assess(
    matches: pd.DataFrame,
    players: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    min_minutes: int = DEFAULT_MIN_MINUTES,
    short_allowed: int = DEFAULT_SHORT_ALLOWED,
    short_floor: int = DEFAULT_SHORT_FLOOR,
) -> pd.DataFrame:
    """Every player with their last `window` minutes and whether they are feasible.

    Columns `m1`..`mN` hold minutes from oldest to most recent match. Rows are
    sorted by total points.
    """
    recent = matches.groupby("player_id").tail(window)
    minutes = recent.groupby("player_id")["minutes"].apply(list)

    table = players.set_index("player_id").join(minutes.rename("recent_minutes"), how="inner")
    values = table["recent_minutes"]
    table["matches"] = values.str.len()
    table["short_matches"] = values.apply(lambda run: sum(value < min_minutes for value in run))
    table["lowest"] = values.apply(min)
    table["avg_minutes"] = values.apply(lambda run: sum(run) / len(run))
    table["feasible"] = (
        (table["matches"] == window)
        & (table["short_matches"] <= short_allowed)
        & ((table["short_matches"] == 0) | (table["lowest"] >= short_floor))
    )

    padded = values.apply(lambda run: [None] * (window - len(run)) + run)
    for index in range(window):
        table[f"m{index + 1}"] = padded.str[index].astype("Int64")

    table = table.drop(columns="recent_minutes").reset_index()
    return table.sort_values("total_points", ascending=False).reset_index(drop=True)


def load_data(raw: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-match minutes and the player table, from `fpl_data.load_all()` output or fetched fresh."""
    raw = raw or load_all()
    return raw["player_matches"], load_players(raw["bootstrap"])


def feasible_players(
    window: int = DEFAULT_WINDOW,
    min_minutes: int = DEFAULT_MIN_MINUTES,
    short_allowed: int = DEFAULT_SHORT_ALLOWED,
    short_floor: int = DEFAULT_SHORT_FLOOR,
) -> pd.DataFrame:
    """Fetch everything and return the full assessed table."""
    matches, players = load_data()
    return assess(matches, players, window, min_minutes, short_allowed, short_floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--min-minutes", type=int, default=DEFAULT_MIN_MINUTES)
    parser.add_argument("--short-allowed", type=int, default=DEFAULT_SHORT_ALLOWED)
    parser.add_argument("--short-floor", type=int, default=DEFAULT_SHORT_FLOOR)
    args = parser.parse_args()

    table = feasible_players(args.window, args.min_minutes, args.short_allowed, args.short_floor)
    feasible = table[table["feasible"]]
    columns = ["player", "team", "position", "price", "total_points", "status"] + [
        f"m{index + 1}" for index in range(args.window)
    ]
    print(f"{len(feasible)} feasible players\n")
    print(feasible[columns].to_string(index=False))


if __name__ == "__main__":
    main()
