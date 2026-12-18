# 12 · Frontends

> **Read this when:** using or changing anything in `apps/`, or adding a page.
> **Last verified:** 2026-12-18 · `b30795e`.

## 12.1 Overview

| App | Command | Purpose | Writes |
|---|---|---|---|
| FPL dashboard | `streamlit run apps/fpl_dashboard.py` | Fixture run and feasible players, from live data | `gwN/data/gw_N_live.json` caches only |
| Name-resolution review | `streamlit run apps/review_name_resolution.py -- --gameweek N` | Check and correct how spoken names were mapped to players | **`data/reference/name_aliases.json`**, `gw_N_name_resolution_reviews.json` |

Each dashboard page also runs on its own (`streamlit run apps/fixture_run.py`). The page scripts and the review app add the repo root to `sys.path` themselves; `fpl_dashboard.py` imports only its pages ([Ch. 3 §3.3](03_setup_and_environment.md)). Legacy frontends (a Tkinter window, two earlier Streamlit apps) are in `archive/` ([Ch. 15](15_history_and_archive.md)).

## 12.2 FPL dashboard

### Structure
- `apps/fpl_dashboard.py`: `st.navigation` with two `st.Page`s, *Fixture run* (default) and *Feasible players*.
- `apps/dashboard_data.py` holds the shared, cached loaders:

| Function | Cache | Does |
|---|---|---|
| `raw_data()` | `st.cache_data`, 15 min | `stats.fpl_data.load_all()` |
| `my_player_ids(team_id)` | 60 min | `gather.my_team.fetch_my_squad(team_id).player_ids`. **Errors are swallowed** and give an empty set, so no stars appear without any message. |
| `player_data()`, `run_data()` | none (built from the cached `raw_data`) | `feasible_players.load_data(…)` and `fixture_run.load_data(…)` |
| `default_run()` | none (recomputed on each rerun) | The fixture run with default `Settings` from the next gameweek |
| `player_run_ease()` | none | Per player: attacker ease for MID/FWD, defender ease for GKP/DEF |
| `refresh_button()` | none | Clears **all** `st.cache_data`. The click reruns the page, but `fixture_run.py` loads its data before the button, so its table shows fresh data only on the next interaction. |

### Fixture run page (`apps/fixture_run.py`)

**Sidebar:**

| Control | Range | Notes |
|---|---|---|
| Start gameweek | remaining gameweeks | Default: next |
| Window | 1–10 | |
| Decay per gameweek | 0.5–1.0 | |
| Rate teams by | xG or Goals | |
| Form lookback | 3, 4, 5, 6, 8, 10, 13, 15, Season | |
| Home advantage strength | 0–2 | |
| Weight on opponent's home/away record | 0–1 | |
| Rank by | "Opponents + own team" (**default**, the combined view) or "Opponents only" | |
| Robustness | Tuners to vary (decay, home strength, venue weight) and samples (100–10,000, default 300) | |
| FPL team ID | defaults to `DEFAULT_TEAM_ID` | |

**Main area:**
- Tabs *Attackers (MID/FWD)* and *Defenders & GK*. Each team row shows:
  - ease and own rating;
  - expected goals, or expected conceded and clean-sheet %;
  - robustness (#1 share, top-3 share, rank range);
  - one tinted cell per gameweek (colour from log ease);
  - the count of feasible players.
- An expander with one-at-a-time Altair charts.
- A multiselect listing the feasible players of chosen teams.

> [!NOTE]
> - The sidebar allows wider tuner ranges (home 0–2, venue 0–1) than the robustness sampling (0.5–1.5 and 0–0.2, `UNCERTAIN_RANGES`). That is by design: the sliders explore, while robustness samples only the plausible range.
> - The feasible-player counts on this page use the **default** minutes rule, not the Feasible-players page's sliders. Settings don't carry between pages.

> [!CAUTION]
> The page caption **hard-codes** backtest results.
> - 0.46 vs 0.12 and 0.35 vs 0.13, and "beats own strength in about 60–70% of windows": checked against `fixture_run_backtest_w5.csv`, which gives 59–69%.
> - "Weighting fixtures more or less than 1:1 made no reliable difference" and "Backtest 2016-17 to 2025-26": these come from analyses **not in this repo**.
> - The lookback help says "3–15 GW lookbacks" were tested, but the saved sweep has only 5, 13 and season.
>
> Update the caption whenever the backtest changes (KI-25).

### Feasible players page (`apps/feasible_players.py`)

**Sidebar:** look back (3–10 matches), minutes per match (45–90), short matches allowed (0 to window), short-match floor, FPL team ID.

**Main area:**
- Search, team and position filters, and an *only mine* toggle.
- Feasible counts per position.
- *Feasible* and *Not feasible* tables: minutes per match `m1..mN`, average, status icon (doubtful / injured / suspended / unavailable), news, price and points. ★ marks your players.
- A **run** column: the player's fixture-run ease, always computed with the **default** fixture-run settings.

`altair` is imported by `apps/fixture_run.py` but not declared in `requirements.txt`; it is installed only as a Streamlit dependency (KI-44).

## 12.3 Name-resolution review app

`streamlit run apps/review_name_resolution.py -- --gameweek N` (default gameweek 4; note the `--` before app arguments).

**Reads:** every JSON in `gwN/transcript_cache/name_resolution_cache/`, plus the alias file.

> [!CAUTION]
> The app reads stale cache entries too, left by earlier prompt versions and alias fingerprints. GW7 has 110 entries for 40 transcripts, so duplicate or outdated mentions can appear (KI-21).

**What you can do:**
- Filter by resolver status and review status.
- Mark each mention *confirmed*, *corrected* (choose the right player), *not a player* or *unsure*.
- Undo the last action.
- Once every mention is reviewed, edit existing aliases ("Review existing aliases"): save a correction or remove an alias.
- Decisions are saved to `gwN/data/gw_N_name_resolution_reviews.json`.

> [!WARNING]
> **These actions write `data/reference/name_aliases.json`** (atomically): Confirm and Correct on a mention, Save correction and Remove alias on an existing alias, and Undo. That file is hand-curated and tracked in git: review the diff and commit it. Every alias change also invalidates the name-resolution cache for all past gameweeks, so re-running an old gameweek afterwards re-pays for name resolution ([Ch. 7 §7.5](07_consensus_nlp_pipeline.md)).

## 12.4 Adding a dashboard page

1. Create `apps/<page>.py`. Copy the `sys.path` root-insert header from an existing page.
2. Get data from `dashboard_data.raw_data()`. Wrap expensive work in `@st.cache_data` with a TTL.
3. Put all analysis logic in `fpl_hq/` (for example `fpl_hq/stats/`), and keep the page to presentation only, so the logic stays testable and backtestable.
4. Register it in `apps/fpl_dashboard.py` with `st.Page(HERE / "<page>.py", title=…, icon=…)`.
5. Declare any new library in `requirements.txt`.
6. Document the page here and add its command to [Ch. 4 §4.3](04_repository_map.md).
