"""Fixture run: which teams face the weakest opponents over the next few gameweeks.

Each team's attack and defence are rated on season averages (xG or goals, for and
against per match). A fixture's ease for attackers is how much the opponent concedes;
for defenders it is how little the opponent creates. Both are adjusted for venue, and
1.00 means an average fixture. A run is the decay-weighted average over the window,
with double gameweeks counting twice and blanks counting zero.

Ported from the "Fixture Run Planner" artifact, including its backtest-chosen defaults
(2016-17 to 2025-26: season-long ratings beat short form windows, xG beats goals,
own-venue weight is best at 0-0.2).

Ease ignores the team itself: an easy run is wasted on a side that can't score, or
one that leaks goals anyway. The combined view multiplies the two, per fixture:
expected goals = own attack x attacker ease; expected conceded = own conceded /
defender ease, and clean sheet chance = exp(-expected conceded) (Poisson). Own
ratings come from the season so far, so they still carry who each team has played.

A robustness check re-runs the table with decay, home strength and venue weight
sampled across plausible ranges, and reports how often each team stays on top.

    python -m fpl_hq.stats.fixture_run [--start 13] [--window 5] [--metric xg]
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from fpl_hq.stats.fpl_data import is_played, load_all

DEFAULT_WINDOW = 5
DEFAULT_DECAY = 1.0
DEFAULT_METRIC = "xg"
DEFAULT_HOME_STRENGTH = 1.0
DEFAULT_VENUE_WEIGHT = 0.1
DEFAULT_LOOKBACK: int | None = None  # gameweeks of form behind team ratings; None = whole season


@dataclass
class Settings:
    start: int
    window: int = DEFAULT_WINDOW
    decay: float = DEFAULT_DECAY
    metric: str = DEFAULT_METRIC  # "xg" or "goals"
    home_strength: float = DEFAULT_HOME_STRENGTH
    venue_weight: float = DEFAULT_VENUE_WEIGHT
    combined: bool = False  # rank on opponents plus the team's own attack/defence
    lookback: int | None = DEFAULT_LOOKBACK  # rate teams on their last N played gameweeks


# Column each side is ranked on (higher is better), by `Settings.combined`.
RANK_COLUMNS = {False: {"att": "att", "def": "def"}, True: {"att": "goals", "def": "cs"}}


def team_matches(
    bootstrap: dict[str, Any], fixtures: list[dict[str, Any]], player_matches: pd.DataFrame
) -> pd.DataFrame:
    """Two rows per finished fixture (one per side): goals and xG for and against."""
    team_xg = player_matches.dropna(subset=["team"]).groupby(["fixture_id", "team"])["xg"].sum()
    rows = []
    for fixture in fixtures:
        if not is_played(fixture):
            continue
        sides = [
            (fixture["team_h"], fixture["team_a"], True, fixture["team_h_score"], fixture["team_a_score"]),
            (fixture["team_a"], fixture["team_h"], False, fixture["team_a_score"], fixture["team_h_score"]),
        ]
        for team, opponent, home, scored, conceded in sides:
            rows.append(
                {
                    "gw": fixture["event"],
                    "team": team,
                    "opp": opponent,
                    "home": home,
                    "gf": scored,
                    "ga": conceded,
                    "xgf": round(float(team_xg.get((fixture["id"], team), 0.0)), 2),
                    "xga": round(float(team_xg.get((fixture["id"], opponent), 0.0)), 2),
                }
            )
    return pd.DataFrame(rows)


def upcoming_fixtures(fixtures: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {"gw": fixture["event"], "h": fixture["team_h"], "a": fixture["team_a"]}
        for fixture in fixtures
        if fixture["event"] and not is_played(fixture)
    ]
    return pd.DataFrame(rows)


class Model:
    """Team ratings and fixture ease for one metric and venue setting."""

    def __init__(self, matches: pd.DataFrame, settings: Settings) -> None:
        self.matches = matches
        self.settings = settings
        self.f, self.a = ("xgf", "xga") if settings.metric == "xg" else ("gf", "ga")
        self.avg = matches[self.f].mean()
        self.fac_home = matches.loc[matches["home"], self.f].mean() / self.avg
        self.fac_away = matches.loc[~matches["home"], self.f].mean() / self.avg
        # League average and home advantage use every match; team ratings use the lookback.
        season = matches.groupby("team")[[self.f, self.a]].mean()
        if settings.lookback:
            # Counted back from the latest played gameweek, so a later start doesn't shrink it.
            matches = matches[matches["gw"] > matches["gw"].max() - settings.lookback]
        # A team with no matches in the lookback falls back to its season rating.
        self.season = matches.groupby("team")[[self.f, self.a]].mean().reindex(season.index).fillna(season)
        # Plain dicts: ease() runs hundreds of times per robustness check.
        self._season = self.season.to_dict("index")
        venue = matches.groupby(["team", "home"])[[self.f, self.a]].agg(["mean", "count"])
        self._venue = {
            (team, home, column): (int(row[(column, "count")]), float(row[(column, "mean")]))
            for (team, home), row in venue.iterrows()
            for column in (self.f, self.a)
        }

    def _venue_record(self, team: int, home: bool, column: str) -> tuple[int, float]:
        return self._venue.get((team, home, column), (0, float("nan")))

    def ease(self, team: int, opponent: int, home: bool) -> tuple[float, float]:
        """(attacker ease, defender ease) for `team` facing `opponent`."""
        k, weight = self.settings.home_strength, self.settings.venue_weight
        team_factor = (self.fac_home if home else self.fac_away) ** k
        opponent_factor = (self.fac_away if home else self.fac_home) ** k

        count, record = self._venue_record(opponent, not home, self.a)
        w = weight if count else 0
        conceded = w * (record if count else 0) + (1 - w) * self._season[opponent][self.a] * team_factor

        count, record = self._venue_record(opponent, not home, self.f)
        w = weight if count else 0
        created = max(0.1, w * (record if count else 0) + (1 - w) * self._season[opponent][self.f] * opponent_factor)

        return conceded / self.avg, self.avg / created


def fixture_run(
    matches: pd.DataFrame, upcoming: pd.DataFrame, teams: dict[int, dict[str, Any]], settings: Settings
) -> tuple[pd.DataFrame, list[int]]:
    """One row per team: attacker and defender run ease, the combined expected goals,
    expected conceded and clean sheet chance, and a fixture cell per gameweek holding
    (opponent, home, attacker ease, defender ease, expected goals, clean sheet chance).

    Returns the table and the gameweeks it covers.
    """
    model = Model(matches, settings)
    gameweeks = [gw for gw in range(settings.start, settings.start + settings.window) if gw <= 38]
    weights = {gw: settings.decay**index for index, gw in enumerate(gameweeks)}
    total_weight = sum(weights.values())

    rows = {
        team_id: {"att": 0.0, "def": 0.0, "goals": 0.0, "conceded": 0.0, "cs": 0.0, **{f"GW{gw}": [] for gw in gameweeks}}
        for team_id in teams
    }
    own = model.season.to_dict("index")
    window_fixtures = upcoming[upcoming["gw"].isin(gameweeks)]
    for gw, home_team, away_team in zip(window_fixtures["gw"], window_fixtures["h"], window_fixtures["a"]):
        for team, opponent, home in ((home_team, away_team, True), (away_team, home_team, False)):
            attack, defence = model.ease(team, opponent, home)
            goals = own[team][model.f] * attack
            conceded = own[team][model.a] / defence
            clean_sheet = math.exp(-conceded)
            row = rows[team]
            for column, value in (("att", attack), ("def", defence), ("goals", goals), ("conceded", conceded), ("cs", clean_sheet)):
                row[column] += weights[gw] * value
            row[f"GW{gw}"].append((teams[opponent]["short_name"], home, attack, defence, goals, clean_sheet))

    table = pd.DataFrame.from_dict(rows, orient="index")
    # Average per fixture (a double gameweek adds two fixtures; the weight sum counts gameweeks).
    fixture_weight = {
        team_id: sum(weights[gw] * len(row[f"GW{gw}"]) for gw in gameweeks) or 1 for team_id, row in rows.items()
    }
    table[["att", "def"]] /= total_weight
    table[["goals", "conceded", "cs"]] = table[["goals", "conceded", "cs"]].div(pd.Series(fixture_weight), axis=0)
    table.insert(0, "team", [teams[team_id]["short_name"] for team_id in table.index])
    table.insert(1, "team_name", [teams[team_id]["name"] for team_id in table.index])
    table["own_attack"] = model.season[model.f]
    table["own_conceded"] = model.season[model.a]
    table.index.name = "team_id"
    return table.reset_index(), gameweeks


# Tuners that express model uncertainty, with the ranges a robustness check samples.
# Start, window and metric are the question being asked, so they stay fixed.
UNCERTAIN_RANGES = {
    "decay": (0.7, 1.0),  # how much nearer fixtures matter more
    "home_strength": (0.5, 1.5),  # half to one-and-a-half times the measured home advantage
    "venue_weight": (0.0, 0.2),  # backtest-supported range
}


def _ranks(matches: pd.DataFrame, upcoming: pd.DataFrame, teams: dict[int, dict[str, Any]], settings: Settings) -> pd.DataFrame:
    table, _ = fixture_run(matches, upcoming, teams, settings)
    table = table.set_index("team")
    columns = RANK_COLUMNS[settings.combined]
    return pd.DataFrame(
        {side: table[columns[side]].rank(ascending=False, method="min").astype(int) for side in ("att", "def")}
    )


def robustness(
    matches: pd.DataFrame,
    upcoming: pd.DataFrame,
    teams: dict[int, dict[str, Any]],
    settings: Settings,
    samples: int = 300,
    seed: int = 0,
    vary: tuple[str, ...] = tuple(UNCERTAIN_RANGES),
) -> pd.DataFrame:
    """How each team's rank holds up when the uncertain tuners are sampled at random.

    One row per team; for each side (`att`, `def`): share of samples at #1 and in the
    top 3, median rank, and best and worst rank.
    """
    rng = random.Random(seed)
    runs = []
    for _ in range(samples):
        sampled = replace(settings, **{name: rng.uniform(*UNCERTAIN_RANGES[name]) for name in vary})
        runs.append(_ranks(matches, upcoming, teams, sampled))
    ranks = pd.concat(runs, keys=range(samples), names=["sample", "team"])

    summary = {}
    for side in ("att", "def"):
        by_team = ranks[side].groupby("team")
        summary[f"{side}_top1"] = by_team.apply(lambda r: (r == 1).mean())
        summary[f"{side}_top3"] = by_team.apply(lambda r: (r <= 3).mean())
        summary[f"{side}_median"] = by_team.median()
        summary[f"{side}_best"] = by_team.min()
        summary[f"{side}_worst"] = by_team.max()
    return pd.DataFrame(summary)


def one_at_a_time(
    matches: pd.DataFrame,
    upcoming: pd.DataFrame,
    teams: dict[int, dict[str, Any]],
    settings: Settings,
    tuner: str,
    steps: int = 11,
) -> pd.DataFrame:
    """Every team's rank as one tuner sweeps its range and the rest stay put (long format)."""
    low, high = UNCERTAIN_RANGES[tuner]
    rows = []
    for step in range(steps):
        value = low + (high - low) * step / (steps - 1)
        ranks = _ranks(matches, upcoming, teams, replace(settings, **{tuner: value}))
        for side in ("att", "def"):
            rows += [{"value": round(value, 3), "team": team, "side": side, "rank": rank} for team, rank in ranks[side].items()]
    return pd.DataFrame(rows)


def load_data(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything the fixture run needs, from `fpl_data.load_all()` output or fetched fresh."""
    raw = raw or load_all()
    bootstrap, fixtures, player_matches = raw["bootstrap"], raw["fixtures"], raw["player_matches"]
    return {
        "teams": {team["id"]: team for team in bootstrap["teams"]},
        "matches": team_matches(bootstrap, fixtures, player_matches),
        "upcoming": upcoming_fixtures(fixtures),
        "next_gw": next(event["id"] for event in bootstrap["events"] if event["is_next"]),
    }


def format_cell(cell: list[tuple[str, bool, float, float]], side: str) -> str:
    if not cell:
        return "blank"
    return " + ".join(
        f"{opp}({'H' if home else 'a'}) {attack if side == 'att' else defence:.2f}"
        for opp, home, attack, defence, *_ in cell
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, help="first gameweek (default: next)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY)
    parser.add_argument("--metric", choices=["xg", "goals"], default=DEFAULT_METRIC)
    args = parser.parse_args()

    data = load_data()
    settings = Settings(args.start or data["next_gw"], args.window, args.decay, args.metric)
    table, gameweeks = fixture_run(data["matches"], data["upcoming"], data["teams"], settings)
    for side, label in (("att", "attackers"), ("def", "defenders & GK")):
        ranked = table.sort_values(side, ascending=False)
        print(f"\nBest runs for {label}, GW{gameweeks[0]}-{gameweeks[-1]}:")
        for row in ranked.to_dict("records"):
            cells = "  ".join(format_cell(row[f"GW{gw}"], side) for gw in gameweeks)
            print(f"  {row['team']:4s} {row[side]:.2f}   {cells}")


if __name__ == "__main__":
    main()
