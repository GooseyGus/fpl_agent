"""Backtest the fixture run: does adding each team's own strength beat opponents alone?

For every past season and every start gameweek, the model is fitted on that season's
matches played before the start, then each team's run over the next `window`
gameweeks is predicted and compared with what actually happened.

Predictors, per side:
    ease      opponents only (the original fixture run)
    own       the team's own season rate only, ignoring opponents
    combined  own x ease (attackers: expected goals) / own / ease (defenders: clean sheet chance)

Targets: goals scored per match (attackers), clean sheets per match (defenders).
Metrics per season and start gameweek, then averaged:
    spearman  rank correlation between predicted and actual across the 20 teams
    top5      actual goals (or clean sheets) per match of the 5 teams each predictor ranks highest

If `combined` beats `own`, the opponent adjustment adds information; if it beats
`ease`, the team's own strength does.

Lookback sweep (--lookbacks): team ratings from only the last N gameweeks before the
start, against the whole season so far ("season"). Scored on every start, and on late
starts only, where every lookback is shorter than the season so far.

    python -m fpl_hq.backtest.fixture_run_backtest [--window 5] [--first-start 6]
    python -m fpl_hq.backtest.fixture_run_backtest --lookbacks 3 5 8 13 season
"""

from __future__ import annotations

import argparse
import math

import pandas as pd

from fpl_hq.paths import BACKTEST_OUTPUT_DIR, HISTORY_DIR, vaastav_season_dir
from fpl_hq.stats import fixture_run as fr

GOALS_SEASONS = [f"{year}-{(year + 1) % 100:02d}" for year in range(2018, 2026)]  # fixtures.csv starts 2018-19
XG_SEASONS = ["2023-24", "2024-25", "2025-26"]  # FPL player xG only starts mid-way through 2022-23 (~GW16)


def _read_csv(path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def season_matches(season: str, with_xg: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Team-match rows (as `fixture_run.team_matches` builds them), fixtures and teams for one season."""
    folder = vaastav_season_dir(season)
    fixtures = _read_csv(folder / "fixtures.csv").dropna(subset=["event", "team_h_score"])
    fixtures["event"] = fixtures["event"].astype(int)
    team_ids = sorted(set(fixtures["team_h"]) | set(fixtures["team_a"]))
    teams = {int(team): {"short_name": str(team), "name": str(team)} for team in team_ids}  # labels unused for scoring

    xg = {}
    if with_xg:
        players = _read_csv(folder / "gws" / "merged_gw.csv")
        players["was_home"] = players["was_home"].astype(str).str.lower().eq("true")
        xg = players.groupby(["fixture", "was_home"])["expected_goals"].sum().to_dict()

    rows = []
    for fixture in fixtures.itertuples():
        for home in (True, False):
            team, opponent = (fixture.team_h, fixture.team_a) if home else (fixture.team_a, fixture.team_h)
            scored, conceded = (fixture.team_h_score, fixture.team_a_score) if home else (fixture.team_a_score, fixture.team_h_score)
            rows.append({
                "gw": fixture.event, "team": int(team), "opp": int(opponent), "home": home,
                "gf": int(scored), "ga": int(conceded),
                "xgf": float(xg.get((fixture.id, home), 0.0)), "xga": float(xg.get((fixture.id, not home), 0.0)),
            })
    schedule = fixtures.rename(columns={"event": "gw", "team_h": "h", "team_a": "a"})[["gw", "h", "a"]]
    return pd.DataFrame(rows), schedule, teams


def _actual(matches: pd.DataFrame, gameweeks: list[int]) -> pd.DataFrame:
    window = matches[matches["gw"].isin(gameweeks)]
    by_team = window.groupby("team")
    return pd.DataFrame({"goals": by_team["gf"].mean(), "cs": by_team["ga"].apply(lambda ga: (ga == 0).mean())})


def _score(predicted: pd.Series, actual: pd.Series) -> dict[str, float]:
    joined = pd.concat([predicted.rename("p"), actual.rename("a")], axis=1).dropna()
    top = joined.sort_values("p", ascending=False).head(5)
    spearman = joined["p"].rank().corr(joined["a"].rank())  # Spearman without needing scipy
    return {"spearman": spearman, "top5": top["a"].mean()}


def backtest(metric: str, window: int, first_start: int, lookback: int | None = None) -> pd.DataFrame:
    seasons = XG_SEASONS if metric == "xg" else GOALS_SEASONS
    rows = []
    for season in seasons:
        matches, schedule, teams = season_matches(season, with_xg=metric == "xg")
        for start in range(first_start, 39 - window + 1):
            history = matches[matches["gw"] < start]
            upcoming = schedule[schedule["gw"].between(start, start + window - 1)]
            if history.empty or upcoming.empty:
                continue
            table, gameweeks = fr.fixture_run(history, upcoming, teams, fr.Settings(start=start, window=window, metric=metric, lookback=lookback))
            table = table.set_index("team_id")
            actual = _actual(matches, gameweeks)

            predictors = {
                "att": {"ease": table["att"], "own": table["own_attack"], "combined": table["goals"]},
                "def": {
                    "ease": table["def"],
                    "own": table["own_conceded"].map(lambda conceded: math.exp(-conceded)),
                    "combined": table["cs"],
                },
            }
            for side, target in (("att", "goals"), ("def", "cs")):
                for name, predicted in predictors[side].items():
                    rows.append({"metric": metric, "season": season, "start": start, "side": side,
                                 "predictor": name, **_score(predicted, actual[target])})
            for side, target in (("att", "goals"), ("def", "cs")):
                rows.append({"metric": metric, "season": season, "start": start, "side": side,
                             "predictor": "league average", "spearman": float("nan"), "top5": actual[target].mean()})
    return pd.DataFrame(rows).assign(lookback=lookback or "season")


def lookback_sweep(window: int, first_start: int, lookbacks: list[int | None]) -> pd.DataFrame:
    return pd.concat(
        [backtest(metric, window, first_start, lookback) for metric in ("goals", "xg") for lookback in lookbacks]
    )


def summarise_sweep(results: pd.DataFrame, late_start: int) -> pd.DataFrame:
    """Mean Spearman per lookback (columns) for each metric, side and predictor; all starts and late starts."""
    scored = results[results["predictor"] != "league average"]
    order = list(dict.fromkeys(scored["lookback"]))
    tables = {}
    for label, frame in (("all starts", scored), (f"starts >= GW{late_start}", scored[scored["start"] >= late_start])):
        tables[label] = (
            frame.pivot_table(index=["metric", "side", "predictor"], columns="lookback", values="spearman", aggfunc="mean")
            [order].round(3)
        )
    return pd.concat(tables, names=["subset"])


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    summary = results.groupby(["metric", "side", "predictor"])[["spearman", "top5"]].mean().round(3)
    wins = (
        results[results["predictor"].isin(["own", "combined"])]
        .pivot_table(index=["metric", "season", "start", "side"], columns="predictor", values="spearman")
        .assign(combined_beats_own=lambda frame: frame["combined"] > frame["own"])
        .groupby(["metric", "side"])["combined_beats_own"].mean().round(2)
    )
    return summary, wins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", type=int, default=fr.DEFAULT_WINDOW)
    parser.add_argument("--first-start", type=int, default=6, help="first start gameweek (needs some matches to rate on)")
    parser.add_argument("--lookbacks", nargs="+", help="sweep team-rating lookbacks, e.g. 3 5 8 13 season")
    args = parser.parse_args()

    if not (HISTORY_DIR / "vaastav").exists():
        raise SystemExit("data/history/vaastav is missing")
    if args.lookbacks:
        lookbacks = [None if value == "season" else int(value) for value in args.lookbacks]
        late_start = max(value for value in lookbacks if value) + 1
        results = lookback_sweep(args.window, args.first_start, lookbacks)
        BACKTEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output = BACKTEST_OUTPUT_DIR / f"fixture_run_lookback_w{args.window}.csv"
        results.to_csv(output, index=False)
        print(f"Fixture run lookback sweep, {args.window}-gameweek windows from GW{args.first_start}")
        print("Mean spearman (rank correlation with what happened; higher is better) per lookback\n")
        print(summarise_sweep(results, late_start).to_string())
        print(f"\nSaved {output.relative_to(BACKTEST_OUTPUT_DIR.parents[2])}")
        return
    results = pd.concat([backtest(metric, args.window, args.first_start) for metric in ("goals", "xg")])
    BACKTEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = BACKTEST_OUTPUT_DIR / f"fixture_run_backtest_w{args.window}.csv"
    results.to_csv(output, index=False)

    summary, wins = summarise(results)
    print(f"Fixture run backtest, {args.window}-gameweek windows from GW{args.first_start}\n")
    print("spearman = rank correlation with what happened (higher is better)")
    print("top5 = actual goals / clean sheets per match of the 5 teams ranked highest\n")
    print(summary.to_string())
    print("\nShare of (season, start) cases where combined ranks teams better than own alone:")
    print(wins.to_string())
    print(f"\nSaved {output.relative_to(BACKTEST_OUTPUT_DIR.parents[2])}")


if __name__ == "__main__":
    main()
