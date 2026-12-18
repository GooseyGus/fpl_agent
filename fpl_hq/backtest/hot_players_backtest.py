"""Backtest form against fixture among the most in-form players.

Across all players, form predicts next-gameweek points better than fixture difficulty,
but much of that is form telling good, nailed players from the rest. This asks the
decision question instead: once you have shortlisted the N hottest players, does form
or fixture better pick out who scores?

For every past season and gameweek `g`:
    eligible  300+ minutes over the last 5 gameweeks, 60+ in at least 4 of them and in
              gameweek g-1, and exactly one fixture in gameweek g
    form      total points over the last 5 gameweeks
    fixture   the fixture run model fitted on matches before g. Attackers (MID/FWD): the
              team's expected goals (own attack x opponent). Defenders (GK/DEF): clean
              sheet chance. `--opponent-only` uses the opponent ease alone instead.
    target    points in gameweek g

Within the top N by form, per gameweek, then averaged:
    rho_*                 Spearman rank correlation with points
    captain by *          points of the single player ranked first (form, fixture, or the
                          sum of both percentile ranks)
    top3 by *             mean points of the three ranked highest
    pts per +1sd *        pooled regression of points on form and fixture, both
                          standardised within each gameweek's group

Ratings use xG for 2023-24 onwards and goals before that (FPL player xG starts in 2022-23).

    python -m fpl_hq.backtest.hot_players_backtest [--top 10 20 30 60 all] [--opponent-only]
"""

from __future__ import annotations

import argparse
import math
import warnings

import numpy as np
import pandas as pd

from fpl_hq.backtest.fixture_run_backtest import _read_csv, season_matches
from fpl_hq.paths import BACKTEST_OUTPUT_DIR, HISTORY_DIR, vaastav_season_dir
from fpl_hq.stats import fixture_run as fr

SEASONS = [f"{year}-{(year + 1) % 100:02d}" for year in range(2018, 2026)]  # fixtures.csv starts 2018-19
XG_FROM = "2023-24"
FORM_WINDOW = 5
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
DEFENSIVE = ["GK", "DEF"]


def season_rows(season: str) -> pd.DataFrame:
    """One row per eligible player per gameweek: form, fixture measures and points that week."""
    metric = "xg" if season >= XG_FROM else "goals"
    matches, _, _ = season_matches(season, with_xg=metric == "xg")
    folder = vaastav_season_dir(season)
    players = _read_csv(folder / "players_raw.csv")
    position = dict(zip(players["id"], players["element_type"].map(POSITIONS)))
    fixtures = _read_csv(folder / "fixtures.csv")[["id", "team_h", "team_a"]].rename(columns={"id": "fixture"})

    gws = _read_csv(folder / "gws" / "merged_gw.csv").merge(fixtures, on="fixture", how="left")
    gws["home"] = gws["was_home"].astype(str).str.lower().eq("true")
    gws["team"] = np.where(gws["home"], gws["team_h"], gws["team_a"])
    gws["opp"] = np.where(gws["home"], gws["team_a"], gws["team_h"])
    weekly = (
        gws.groupby(["element", "GW"])
        .agg(pts=("total_points", "sum"), mins=("minutes", "sum"), fixtures=("fixture", "size"),
             team=("team", "first"), opp=("opp", "first"), home=("home", "first"))
        .reset_index()
    )

    frames = []
    for gw in range(FORM_WINDOW + 2, 39):
        recent = weekly[weekly["GW"].between(gw - FORM_WINDOW, gw - 1)]
        form = recent.groupby("element").agg(
            form=("pts", "sum"), mins=("mins", "sum"), starts=("mins", lambda minutes: (minutes >= 60).sum())
        )
        last = weekly[weekly["GW"] == gw - 1].set_index("element")["mins"].rename("last_mins")
        form = form.join(last).fillna({"last_mins": 0})
        form = form[(form["mins"] >= 300) & (form["starts"] >= FORM_WINDOW - 1) & (form["last_mins"] >= 60)]
        upcoming = weekly[(weekly["GW"] == gw) & (weekly["fixtures"] == 1)].set_index("element")
        frame = form.drop(columns="mins").join(upcoming[["pts", "team", "opp", "home"]], how="inner")
        if frame.empty:
            continue

        model = fr.Model(matches[matches["gw"] < gw], fr.Settings(start=gw, metric=metric))
        own = model.season.to_dict("index")
        ease = [model.ease(int(team), int(opp), bool(home)) for team, opp, home in zip(frame["team"], frame["opp"], frame["home"])]
        frame["pos"] = frame.index.map(position)
        frame["att_ease"] = [attack for attack, _ in ease]
        frame["def_ease"] = [defence for _, defence in ease]
        frame["team_goals"] = [own[int(team)][model.f] * attack for team, (attack, _) in zip(frame["team"], ease)]
        frame["cs_chance"] = [math.exp(-own[int(team)][model.a] / defence) for team, (_, defence) in zip(frame["team"], ease)]
        frames.append(frame.reset_index().assign(season=season, gw=gw))
    return pd.concat(frames, ignore_index=True)


def load(seasons: list[str]) -> pd.DataFrame:
    return pd.concat([season_rows(season) for season in seasons], ignore_index=True)


def with_fixture(rows: pd.DataFrame, opponent_only: bool) -> pd.DataFrame:
    """Add `fixture`: the per-position measure each player is ranked on."""
    defensive = rows["pos"].isin(DEFENSIVE)
    if opponent_only:
        fixture = np.where(defensive, rows["def_ease"], rows["att_ease"])
    else:
        fixture = np.where(defensive, rows["cs_chance"], rows["team_goals"])
    return rows.assign(fixture=fixture)


def _standardise(values: pd.Series) -> pd.Series:
    return (values - values.mean()) / (values.std() or 1)


def score(rows: pd.DataFrame, top: int | None) -> dict[str, float]:
    """All metrics for the top `top` players by form (every eligible player when None)."""
    correlations, captains, threes, groups = [], [], [], []
    for _, group in rows.groupby(["season", "gw"]):
        group = group.sort_values(["form", "element"], ascending=[False, True])
        group = group.head(top) if top else group
        if len(group) < 5:
            continue
        group = group.assign(both=group["form"].rank(pct=True) + group["fixture"].rank(pct=True))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            correlations.append({column: group[column].rank().corr(group["pts"].rank()) for column in ("form", "fixture")})
        captains.append({**{column: group.nlargest(1, column)["pts"].mean() for column in ("form", "fixture", "both")},
                         "random": group["pts"].mean()})
        threes.append({column: group.nlargest(3, column)["pts"].mean() for column in ("form", "fixture", "both")})
        groups.append(group.assign(z_form=_standardise(group["form"]), z_fixture=_standardise(group["fixture"])))

    pooled = pd.concat(groups)
    design = np.column_stack([np.ones(len(pooled)), pooled["z_form"], pooled["z_fixture"]])
    _, per_form, per_fixture = np.linalg.lstsq(design, pooled["pts"], rcond=None)[0]
    correlation, captain, three = (pd.DataFrame(values).mean() for values in (correlations, captains, threes))
    return {
        "rho form": correlation["form"],
        "rho fixture": correlation["fixture"],
        "captain by form": captain["form"],
        "captain by fixture": captain["fixture"],
        "captain by form+fixture": captain["both"],
        "captain at random": captain["random"],
        "top3 by form": three["form"],
        "top3 by fixture": three["fixture"],
        "top3 by form+fixture": three["both"],
        "pts per +1sd form": per_form,
        "pts per +1sd fixture": per_fixture,
        "gameweeks": len(groups),
    }


def summarise(rows: pd.DataFrame, tops: list[int | None]) -> pd.DataFrame:
    """One block per (position group, seasons): metrics (rows) by shortlist size (columns)."""
    attackers = ~rows["pos"].isin(DEFENSIVE)
    subsets = {
        ("attackers", "all seasons"): rows[attackers],
        ("attackers", f"{XG_FROM} on (xG)"): rows[attackers & (rows["season"] >= XG_FROM)],
        ("defenders", "all seasons"): rows[~attackers],
    }
    tables = {
        key: pd.DataFrame({f"top {top}" if top else "all": score(subset, top) for top in tops})
        for key, subset in subsets.items()
    }
    return pd.concat(tables, names=["positions", "seasons", "metric"]).round(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top", nargs="+", default=["10", "20", "30", "60", "all"], help="shortlist sizes; 'all' = every eligible player")
    parser.add_argument("--opponent-only", action="store_true", help="rank fixtures on opponent ease alone, ignoring own team strength")
    args = parser.parse_args()

    if not (HISTORY_DIR / "vaastav").exists():
        raise SystemExit("data/history/vaastav is missing")
    tops = [None if value == "all" else int(value) for value in args.top]
    rows = with_fixture(load(SEASONS), args.opponent_only)
    summary = summarise(rows, tops)

    BACKTEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_opponent_only" if args.opponent_only else ""
    rows.to_csv(BACKTEST_OUTPUT_DIR / f"hot_players_rows{suffix}.csv", index=False)
    output = BACKTEST_OUTPUT_DIR / f"hot_players_backtest{suffix}.csv"
    summary.to_csv(output)

    pd.set_option("display.width", 200)
    fixture = "opponent ease only" if args.opponent_only else "own strength x opponent"
    print(f"Form ({FORM_WINDOW}-gameweek points) vs fixture ({fixture}) among the top N players by form, {SEASONS[0]} to {SEASONS[-1]}\n")
    for (positions, seasons), block in summary.groupby(level=[0, 1], sort=False):
        print(f"== {positions}, {seasons} ==")
        print(block.droplevel([0, 1]).to_string(), "\n")
    print(f"Saved {output.relative_to(BACKTEST_OUTPUT_DIR.parents[2])}")


if __name__ == "__main__":
    main()
