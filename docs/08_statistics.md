# 8 · Statistics

> **Read this when:** changing `fpl_hq/stats/feasible_players.py` or `fpl_hq/stats/fixture_run.py`, the statistics notebook, or any fixture-difficulty logic.
> **Last verified:** 2026-12-18 · `b30795e`.

## 8.1 Overview

| Analysis | Question | Code | Shown in |
|---|---|---|---|
| Feasible players | Who reliably plays long minutes? | `stats/feasible_players.py` | Dashboard page, CLI |
| Fixture run | Which teams have the easiest upcoming opponents, and who will score or keep clean sheets? | `stats/fixture_run.py` | Dashboard page, CLI |
| Statistics snapshot | Each player's form, totals and fixture difficulty before the deadline | `notebooks/pipeline/statistics_processor.ipynb` | Input to the consensus pipeline and report |

The first two read live data through `stats/fpl_data.load_all()` ([Ch. 6 §6.3](06_fpl_api_and_data_gathering.md)). They are free and fast. The `fpl_hq/stats/__init__.py` docstring also promises an xG over/under-performance analysis that doesn't exist (KI-27).

## 8.2 Feasible players

**Rule (method 1):** a player is feasible when, across their last `window` finished matches:
- every match reached `min_minutes`,
- except up to `short_allowed` "short" matches, which must still reach `short_floor`.

Defaults: 5 matches, 75 minutes, 1 short match allowed down to 60.
- 83, 72, 90, 85, 81 passes.
- A single 45, or two 70s, fails.
- A player with fewer than `window` matches fails.

**Counting:**
- Matches are fixtures listed for the player in `event/N/live` `explain`. A player in the squad who didn't play is listed with 0 minutes, so injuries and benchings count as short matches.
- Blank gameweeks are skipped. Both legs of a double gameweek count. Matches finished in a gameweek still in progress are included. A mid-season transfer carries the player's history over.

**API:**
- `load_players(bootstrap)` gives `player_id, player, team, team_name, position, price, total_points, status, news, chance_next`.
- `assess(matches, players, window, min_minutes, short_allowed, short_floor)` adds `m1..mN` (oldest to newest), `matches`, `short_matches`, `lowest`, `avg_minutes` and `feasible`, sorted by total points.

> [!NOTE]
> This is a backward-looking rule, not a forecast. It ignores `status`, `news` and `chance_next` (the dashboard displays them), and it ignores rotation risk ahead. A forecast model exists in the archive ([Ch. 15 §15.3](15_history_and_archive.md)). It is the top porting priority ([Ch. 16 §16.4](16_known_issues_and_roadmap.md)).

## 8.3 Fixture run

### Data
- `team_matches()`: two rows per played fixture, one per side, with `gw, team, opp, home, gf, ga, xgf, xga`. Team xG is the sum of its players' gameweek xG (`stats.expected_goals` from `event/N/live/`), split by minutes across a double gameweek's fixtures. `explain` supplies only each player's fixtures and minutes. Players who have changed club are left out.
- `upcoming_fixtures()`: unplayed fixtures that have a gameweek. Postponed fixtures with no date are skipped.

### Settings (`Settings` dataclass)

| Field | Default | Meaning |
|---|---|---|
| `start` | none (required); the CLI and dashboard pass the next gameweek | First gameweek of the window |
| `window` | 5 | Gameweeks in the run (capped at GW38) |
| `decay` | 1.0 | Weight of the i-th gameweek is `decay**i` (1 = all equal) |
| `metric` | `xg` | `xg` or `goals` |
| `home_strength` | 1.0 | Exponent `k` on the measured home advantage. 0 removes the league-wide home advantage, but the opponent's own home/away record still counts through `venue_weight`. |
| `venue_weight` | 0.1 | Weight `w` given to the opponent's record at this venue, vs its season average |
| `combined` | `False` | Rank on the combined view (expected goals, clean sheet) instead of opponent ease alone |
| `lookback` | `None` | Rate teams on their last N played gameweeks. `None` means the whole season. |

The defaults come from a backtest in an external "Fixture Run Planner" artifact (2016-17 to 2025-26). It found that season-long ratings beat short windows, xG beats goals, and the best venue weight is 0–0.2. That code is not in this repo; the in-repo backtests are in [Ch. 11](11_backtesting.md).

### The model (`Model`)
- **League figures** (always from every match):
  - `avg` = mean goals (or xG) per team per match;
  - `fac_home` = home sides' mean ÷ `avg`;
  - `fac_away` = away sides' mean ÷ `avg`.
- **Team ratings:** each team's mean for and against, over the season or the `lookback` window, falling back to the season figure. Venue records (for and against, home and away) use the same window.
- **Ease for `team` playing `opponent`:**
  - `team_factor` = `fac_home^k` if home, else `fac_away^k`. `opponent_factor` is the reverse.
  - *Attacker ease* = [`w`·(opponent's conceded at that venue) + (1−`w`)·(opponent's season conceded)·`team_factor`] ÷ `avg`.
  - *Defender ease* = `avg` ÷ max(0.1, `w`·(opponent's created at that venue) + (1−`w`)·(opponent's season created)·`opponent_factor`).
  - 1.00 is an average fixture. Higher is easier. `w` is 0 when the opponent has no match at that venue yet.

### The run (`fixture_run()`)

For every fixture in the window it computes:
- `att` and `def` (the eases above);
- **combined:** `goals` = own attack × attacker ease, `conceded` = own conceded ÷ defender ease, `cs` = exp(−conceded) (Poisson clean-sheet chance).

How these are averaged:

| Columns | Averaging | Effect |
|---|---|---|
| `att`, `def` | Weighted sum ÷ the sum of **gameweek** weights | A double gameweek counts twice and a blank counts zero (volume included) |
| `goals`, `conceded`, `cs` | Weighted sum ÷ the sum of **fixture** weights | An average per fixture: a double gameweek gets no extra credit and a blank no penalty |

> [!CAUTION]
> The dashboard ranks on the **combined** view by default. That view averages per fixture, so double and blank gameweeks don't affect the ranking (KI-24). FPL scores per gameweek, so treat combined rankings with caution in weeks with doubles or blanks, or check the `att`/`def` columns too. The own ratings are not adjusted for the strength of opponents already faced (stated in the module docstring).

Output: one row per team with `team, team_name, att, def, goals, conceded, cs, own_attack, own_conceded`, plus one `GW<n>` cell per gameweek. Each cell is a list of `(opponent, home, att_ease, def_ease, goals, cs)`, so it holds two entries in a double gameweek and is empty in a blank.

`RANK_COLUMNS` = `{False: att/def, True: goals/cs}` sets which columns rank each side.

### Robustness
- `robustness(…, samples=300, seed=0)` re-runs the table with the uncertain tuners sampled uniformly from `UNCERTAIN_RANGES`:
  - `decay` 0.7–1.0;
  - `home_strength` 0.5–1.5;
  - `venue_weight` 0–0.2.
- For each side it reports the share of samples at #1 and in the top 3, plus the median, best and worst rank.
- Start, window and metric stay fixed, because they define the question.
- `one_at_a_time(…, tuner, steps=11)` sweeps one tuner and returns every team's rank, in long format, for charts.

### CLI

`python -m fpl_hq.stats.fixture_run [--start N] [--window 5] [--decay 1.0] [--metric xg|goals]` prints the opponents-only rankings. There are no flags for `combined` or `lookback`, `home_strength` or `venue_weight` (KI-25).

## 8.4 Statistics snapshot notebook

`notebooks/pipeline/statistics_processor.ipynb` (set `gameweek` in cell 3). Cell by cell:

| Cell | Does | Writes |
|---|---|---|
| 1 | Finds the repo root, `chdir`s there, imports `paths` | none |
| 4 | Fetches the target gameweek's fixtures | `gw_N_api_data_fixtures.json` |
| 5 | Team goal form: goals for and against over each team's last 5 matches, read from the **saved** fixture files of gameweeks N−1 … N−5 | Adds `team_h_stats` and `team_a_stats` to the same file |
| 6 | Fixture run by FPL FDR, over the next 5 gameweeks | used in cell 11 |
| 7 | **Overwrites** `data/reference/team_lookup.json` and `element_lookup.json` | reference files (KI-04) |
| 8 | For each completed gameweek whose player-stats file is missing or empty, fetches `element-summary` for **every player** (about 700 requests each time, KI-05) | `gw_M_api_data_player_stats.json` in each completed gameweek's folder |
| 9 | The owner's picks for each completed gameweek (`my_team_id` is hard-coded) | `gw_M_my_team_picks.json` in each completed gameweek's folder |
| 10–11 | Aggregates totals, per-appearance averages, per-90 figures, last-1/3/5 form, upcoming fixture and run | `gw_N_aggregated_player_form.json` ([Ch. 5 §5.6](05_data_layout.md)) |

> [!CAUTION]
> Cell 5 reads the fixture files saved by earlier runs. Each holds whatever the API returned when that gameweek's notebook last ran, often **before kick-off**: GW4's and GW7's files contain 0 of 10 scores, GW3's 8 of 10 and GW6's 9 of 10 (GW1, GW2 and GW5 are complete). `opponent_form` therefore silently leaves matches out. The cell also raises `FileNotFoundError` when any of the previous 5 gameweek files is missing, and GW8–15 are missing. **The notebook cannot run for GW9 onwards** until this is fixed (KI-03).
>
> Fix: compute team form from `stats/fpl_data.team_matches()`, which uses live, complete results.

## 8.5 Fixture-difficulty methods

Several independent ways of rating fixtures exist. None has been reconciled with the others (KI-28).

| # | Method | Where | Used for | Backtested? |
|---|---|---|---|---|
| 1 | FPL FDR (1–5, set by FPL) | Statistics notebook cells 6 and 10 (`upcoming_fixture.difficulty`, `fixture_run.average_difficulty`) | Report fixture text, `backtest/signals.form_fixture` = form × (1 + 0.1 × (3 − FDR)) | Only as part of `form_fixture` (tiny sample) |
| 2 | FDR multiplier: 0.8–1.2 for the next fixture, 0.8–1.0 for the 5-fixture version (KI-35) | `optimiser/run_dual_optimiser.py` (`opp_adj_…`: next fixture; `adv_opp_adj_…`: next 5 weighted 50/25/15/7/3) | Squad-selection variants | No |
| 3 | FDR heuristic score | `reports/fpl_report_v2.py` `data_score`: (6 − FDR)×4 + (6 − run FDR)×3 + opponent goals against | Legacy report | No |
| 4 | Opponent goal form | Statistics notebook cell 5 (`opponent_form`) | Aggregated snapshot (report context) | No, and broken (KI-03) |
| 5 | **Fixture-run ease and combined** (xG, venue-adjusted) | `stats/fixture_run.py` | Dashboard, hot-players backtest | **Yes**, multi-season ([Ch. 11](11_backtesting.md)) |

The best-validated method (5) is not used by the report or the optimisers. FPL's FDR (1) was never used as a baseline in the fixture-run backtest.
