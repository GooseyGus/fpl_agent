# 11 · Backtesting

> **Read this when:** testing whether a signal or model works, changing `fpl_hq/backtest/`, or quoting results.
> **Last verified:** 2026-12-18. Results below were re-run (consensus) or summarised from the saved CSVs (fixture run, hot players) on that date.

## 11.1 Overview

| Backtest | Question | Data | Status |
|---|---|---|---|
| `run_backtest.py` | Does expert consensus (or Bradley–Terry) rank players by next-gameweek points better than simple baselines? | This season's NLP outputs and final points (GW4, 5, 7) | WORKING, tiny sample |
| `fixture_run_backtest.py` | Does the fixture run predict team goals and clean sheets over the next 5 gameweeks? Which predictor is best? | vaastav, 2018-19 to 2025-26 | WORKING |
| `hot_players_backtest.py` | Among in-form players, is form or fixture the better guide to points? | vaastav, 2018-19 to 2025-26 | WORKING |

The two historical backtests need `data/history/vaastav/`, which is not in git ([Ch. 3 §3.6](03_setup_and_environment.md)). Outputs go to `data/<season>/backtest/` (KI-41).

## 11.2 Consensus backtest (`run_backtest.py`)

```
python -m fpl_hq.backtest.run_backtest [--gameweeks 4 5 7] [--output results.csv]
```

**Method:**
- **Gameweeks:** by default, every finished and `data_checked` gameweek whose extractions use numeric stances (`backtest/data.has_numeric_extractions`). Early gameweeks used text labels. In practice that means GW4, GW5 and GW7.
- **Pre-deadline inputs:** `gw_N_aggregated_player_form.json` (snapshot), extractions and comparisons.
- **Outcome:** final points from `event/N/live/`, cached as `gw_N_final_points.json`.
- **Signals** (`signals.py`):
  - `consensus` (combined score; unmentioned = 3.0);
  - `bt` (Bradley–Terry strength; unmentioned = 0);
  - `ownership`, `net_transfers`;
  - `form` (last-3 points per appearance);
  - `form_fixture` = form × (1 + 0.1 × (3 − FDR)).
- **Universes:**
  - `compared`: players in at least one comparison, so consensus and BT are scored on the same set;
  - `mentioned`: any stance;
  - `active`: played in the last 3 gameweeks, or was mentioned or compared.
- **Metrics:**
  - `spearman`: rank correlation of signal vs points;
  - `position_spearman`: mean within-position Spearman, for positions with ≥ 5 players;
  - `top10_points`: mean points of the signal's top 10.
- `(random)` gives the chance level.

**Results** (means over GW4, 5, 7; re-run 2026-12-18):

| Signal | Compared ρ | Mentioned ρ | Active ρ | Mentioned top-10 pts | Active top-10 pts |
|---|---|---|---|---|---|
| consensus | **0.48** | 0.35 | 0.24 | 5.53 | **5.53** |
| bt | 0.35 | 0.31 | 0.15 | **5.57** | 5.30 |
| form_fixture | 0.41 | **0.40** | **0.43** | 5.47 | 4.73 |
| form | 0.39 | 0.38 | 0.43 | 3.63 | 3.07 |
| ownership | 0.40 | 0.36 | 0.39 | 4.97 | 4.97 |
| net_transfers | 0.19 | 0.21 | 0.12 | 4.73 | 4.90 |
| (random) | 0 | 0 | 0 | 3.11 | 2.23 |

**Reading:**
- Consensus ranks well among players the experts discuss, and its top-10 picks score well.
- Across all active players, form and ownership rank better, because consensus gives everyone unmentioned the same 3.0.
- Results swing wildly by gameweek (consensus top 10: 8.2 points in GW4, 2.8 in GW5). **Three gameweeks prove nothing yet** (KI-40).
- Each run prints the recommendations it dropped as unresolvable, for example "Unai Emery's Aston Villa players" (KI-18).

## 11.3 Fixture-run backtest (`fixture_run_backtest.py`)

```
python -m fpl_hq.backtest.fixture_run_backtest [--window 5] [--first-start 6] [--lookbacks 5 13 season]
```

**Method:**
- For every season and every start gameweek from `--first-start` on (24–29 starts per season), it fits `stats.fixture_run` on matches **before** the start and predicts the next `window` gameweeks.
- Predictors:
  - `ease`: opponents only;
  - `own`: the team's own attack or defence;
  - `combined`: own × ease;
  - league-average baseline.
- Targets: actual goals per match (attackers) and clean sheets per match (defenders).
- Scores: Spearman over the 20 teams, and `top5` (the actual per-match outcome of the predictor's top-5 teams).
- Metrics: goals for 2018-19 to 2025-26 (8 seasons); xG for 2023-24 to 2025-26 (3 seasons, because vaastav xG is complete only from 2023-24).
- Output: `fixture_run_backtest_w5.csv`, or `fixture_run_lookback_w5.csv` with `--lookbacks`. The saved `fixture_run_backtest_w5.csv` has no `lookback` column, so an earlier version of the script wrote it; its numbers equal the `season` rows of the lookback CSV.

**Results** (mean Spearman; top-5 per-match outcome in brackets):

| Metric | Side | combined | own | ease | league avg |
|---|---|---|---|---|---|
| xG | attack | **0.458** (1.89 goals) | 0.426 (1.90) | 0.123 (1.65) | (1.51) |
| xG | defence | **0.348** (0.32 CS) | 0.286 (0.29) | 0.134 (0.27) | (0.23) |
| goals | attack | **0.459** (1.86) | 0.440 (1.84) | 0.087 (1.50) | (1.42) |
| goals | defence | **0.274** (0.35) | 0.222 (0.33) | 0.111 (0.29) | (0.27) |

**Lookback sweep:** season-long ratings beat 13- and 5-gameweek windows in every combination but one (xG attack combined: season 0.458, 13 GWs 0.434, 5 GWs 0.371). The exception is xG defence on the team's own rate alone, where 5 GWs edges it (0.297 vs 0.286); the dashboard has no such view. Only 5, 13 and season were saved, yet the dashboard help says "Backtest (2018-19 to 2025-26, 3–15 GW lookbacks): the whole season predicts best for every view" (KI-25).

**Reading:**
- Opponent ease on its own is weak (ρ ≈ 0.1). A team's own strength matters far more.
- The combined view is best, which is why the dashboard ranks on it by default. Mind KI-24, though: its averaging ignores double and blank gameweeks.
- The dashboard caption hard-codes these numbers (0.46 vs 0.12 attack, 0.35 vs 0.13 defence). Update `apps/fixture_run.py` if they change.

**Caveats:**
- Uses fixtures as actually played, so rescheduled gameweeks are known in hindsight (slight look-ahead).
- No FPL-FDR baseline (KI-28).
- Output saved in the season folder, although the study covers past seasons (KI-41).

## 11.4 Hot-players backtest (`hot_players_backtest.py`)

```
python -m fpl_hq.backtest.hot_players_backtest [--top 10 20 30 60 all] [--opponent-only]
```

**Method:**
- 2018-19 to 2025-26: 245 gameweeks, 96 of them in the xG era.
- A player is eligible in gameweek g with: 300+ minutes over the last 5 gameweeks, 60+ minutes in at least 4 of them **and** in g−1, and exactly one fixture in g (doubles excluded).
- `form` = points over the last 5 gameweeks.
- `fixture` = team expected goals (attackers) or clean-sheet chance (defenders), from `stats.fixture_run.Model` fitted on matches before g. With `--opponent-only`, opponent ease is used instead.
- For shortlists of the top N by form, it compares:
  - Spearman vs points;
  - points of the captain chosen by each rule;
  - top-3 points;
  - points per +1 standard deviation (pooled regression).
- Output: `hot_players_backtest.csv` and `hot_players_rows.csv` (4 MB).

**Results** (Spearman ρ, form vs fixture):

| Group | Top 10 | Top 20 | Top 60 | All |
|---|---|---|---|---|
| Attackers, all seasons | 0.08 vs **0.10** | 0.11 vs **0.12** | **0.16** vs 0.13 | **0.18** vs 0.13 |
| Attackers, xG era | 0.04 vs **0.16** | 0.08 vs **0.15** | **0.16** vs 0.15 | **0.17** vs 0.15 |
| Defenders, all seasons | 0.04 vs **0.20** | 0.04 vs **0.20** | 0.11 vs **0.21** | 0.13 vs **0.21** |

- Captaincy among the top-10 attackers: by form 5.59 points, by fixture 5.57, random 4.38.
- In the xG era, form + fixture among the top 20 scores 6.20.

**Conclusion** (also in the README): *shortlist on form, then pick on fixture.* For defenders, fixture wins at every shortlist size.

## 11.5 Evaluations elsewhere

| Where | What | Trust |
|---|---|---|
| `notebooks/research/expected_points.ipynb` | Expected-points baselines, MAE ≈ 1.02 for an exponentially weighted 5-gameweek average | Low: tuned and tested on the same season, with look-ahead ([Ch. 13](13_notebooks.md)) |
| `notebooks/research/neural_network.ipynb` | MLP, test MAE 0.991 vs 1.079 for a rolling 3-gameweek average | Low: contaminated lags, leaks ([Ch. 13](13_notebooks.md)) |
| `notebooks/research/Transfer_Squad_Selection.ipynb` | Full 2020-21 season simulation, 4,634 points | Low: wrong free-transfer rules, chips refunded ([Ch. 13](13_notebooks.md)) |
| `archive/legacy/FPL_Monitor` | Minutes model: start AUC 0.951; minutes MAE 13–14.5 in a walk-forward test | Medium ([Ch. 15](15_history_and_archive.md)) |

## 11.6 Adding a backtest

1. Create `fpl_hq/backtest/<name>.py` with an `argparse` `main()`.
2. Read data only through `fpl_hq.paths` (`vaastav_season_dir`, `gw_data_dir`).
3. **Use only information available before the decision.**
   - vaastav rows are point-in-time per gameweek.
   - This season's `aggregated_player_form` is the pre-deadline snapshot.
   - Never use `bootstrap` season totals as features for past gameweeks.
4. Report against a naive baseline and a random baseline.
5. Write the CSV to `BACKTEST_OUTPUT_DIR`, and record the results and their date in this chapter.
6. If a dashboard or report quotes the result, update that text too.
