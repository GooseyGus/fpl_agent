"""Shared FPL API access for the stats modules: bootstrap, fixtures and per-match player data."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import requests

from fpl_hq.paths import gw_data_dir

FPL_API = "https://fantasy.premierleague.com/api"


def get(endpoint: str) -> Any:
    response = requests.get(f"{FPL_API}/{endpoint}", timeout=30)
    response.raise_for_status()
    return response.json()


def live(gameweek: int, data_checked: bool) -> dict[str, Any]:
    """Live data for one gameweek, cached on disk once FPL has finalised it."""
    cache_path = gw_data_dir(gameweek) / f"gw_{gameweek}_live.json"
    if data_checked and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    payload = get(f"event/{gameweek}/live/")
    if data_checked:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def is_played(fixture: dict[str, Any]) -> bool:
    return bool(fixture["finished"] or fixture["finished_provisional"])


def load_player_matches(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per player per finished fixture they were listed for, oldest first.

    `team` is the player's side in that fixture: their current club, or None when
    they have since moved and the side can't be told (their xG is then left out of
    team totals; it only matters after mid-season transfers). FPL only gives
    xG per gameweek, so in a double gameweek it is split by each match's minutes.
    """
    played = {fixture["id"]: fixture for fixture in fixtures if is_played(fixture)}
    current_team = {element["id"]: element["team"] for element in bootstrap["elements"]}
    rows = []
    for event in bootstrap["events"]:
        if not (event["finished"] or event["is_current"]):
            continue
        for element in live(event["id"], bool(event["data_checked"]))["elements"]:
            gameweek_xg = float(element["stats"]["expected_goals"])
            matches = []
            for match in element["explain"]:
                fixture = played.get(match["fixture"])
                if fixture is None:
                    continue
                minutes = next((s["value"] for s in match["stats"] if s["identifier"] == "minutes"), 0)
                matches.append((fixture, int(minutes)))
            total_minutes = sum(minutes for _, minutes in matches)
            for fixture, minutes in matches:
                team = current_team[element["id"]]
                if team not in (fixture["team_h"], fixture["team_a"]):
                    team = None
                share = minutes / total_minutes if total_minutes else 0
                rows.append(
                    {
                        "player_id": element["id"],
                        "gameweek": event["id"],
                        "fixture_id": fixture["id"],
                        "kickoff_time": fixture["kickoff_time"],
                        "team": team,
                        "minutes": minutes,
                        "xg": gameweek_xg * share if len(matches) > 1 else gameweek_xg,
                    }
                )
    table = pd.DataFrame(rows).drop_duplicates(["player_id", "fixture_id"])
    return table.sort_values(["player_id", "kickoff_time"]).reset_index(drop=True)


def load_all() -> dict[str, Any]:
    """Bootstrap, every fixture and per-match player data: one fetch shared by the stats modules."""
    bootstrap = get("bootstrap-static/")
    fixtures = get("fixtures/")
    return {"bootstrap": bootstrap, "fixtures": fixtures, "player_matches": load_player_matches(bootstrap, fixtures)}
