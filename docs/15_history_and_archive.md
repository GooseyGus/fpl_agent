# 15 · History and Archive

> **Read this when:** you wonder why something is built the way it is, want to reuse legacy code, or need old data.
> **Last verified:** 2026-12-18. Based on a read-only survey of `archive/legacy/`.

## 15.1 Lineage

`fpl_hq` is the seventh FPL project by the same owner. `archive/` is **gitignored**, so a fresh clone does not contain it. It exists only on the original machine, or wherever it was copied at handover.

| # | Project (`archive/legacy/…`) | Active | Own git? | Purpose | Fate |
|---|---|---|---|---|---|
| 1 | `fpl_optimiser` (V1) | Aug–Sep 2025 (uncommitted work to about Jan 2026) | Yes | Weekly 2025-26 transfer optimiser on FPL `ep_next`, with a Tkinter output window | Model design absorbed. Snapshots kept. |
| 2 | `fpl_optimiser_V2` | Nov 2025 | Yes | Streamlit app: data collection, 3-tier expected points, backtester, V1 optimiser | Data only |
| 3 | `fpl_optimiser_V3` | Nov 2025 | No | Abandoned clean-up of V2; cannot run (broken imports) | Data only |
| 4 | `FPL_Monitor` | Jan–Feb 2026 | Yes | Streamlit monitor plus **ML minutes, haul and expected-points models** | Data only. **The most valuable code that has not been ported.** |
| 5 | `fpl-data-fetcher` | Jan 2026 | Yes | Small pip package wrapping the FPL API | Superseded by `stats/fpl_data.py` |
| 6 | `fpl_analysis` | Apr–Jun 2026 | No | vaastav cleaning 2016-25, name/id reconciliation | Superseded by `data/history/vaastav/` |
| 7 | `fpl_2026_27` | Jun–Oct 2026 | No | Direct predecessor: pre-season optimiser, research notebooks | Fully absorbed into `fpl_hq` |

The README says each archived project "keeps its own git history". Only four of the seven have a `.git` folder (KI-48). V1, V2 and FPL_Monitor also contain uncommitted work.

## 15.2 Project notes

### `fpl_optimiser` (V1)
- **Entry:** `fpl_workflow.py` → `gameweek_manager.py` → `update_optimiser.py` (rewrites the CSV path inside `optimiser.py` with a regex) → `squad_selection_model/optimiser.py`. Results show in a Tkinter window.
- **Model:** PuLP with 13 variable families, **including the captain**. The objective is starters' `ep_next` + captain counted twice − 4-point hits − a position-weighted "opposing teams" penalty + a next-5 FDR term (both weights were last set to 0).
- **Kept:**
  - GW1–16 and GW20 snapshots in `data/history/2025-26_snapshots/fpl_optimiser_v1/` (honest point-in-time `ep_next` and FDR);
  - the variable design (now `optimiser/transfer_optimizer.py`);
  - the Free Hit revert logic (now automatic in `gather/my_team.py`).
- **Worth porting:** captain inside the objective, and optionally the opposing-teams penalty.

### `fpl_optimiser_V2`
- Three expected-points tiers: `ep_next`; a hand formula (3-gameweek rolling points × home × position × minutes); sklearn LinearRegression on about 25 features.
- Per-gameweek and per-position MAE/RMSE backtester.
- `feature_engineering.py` shifts features correctly by one gameweek, a reusable pattern.
- **Leaks:** season columns come from one bootstrap snapshot, and it uses a random train/test split. Its `gameweek_data.csv` (kept in snapshots) is **not** safe for validation.

### `FPL_Monitor`, highest value
- **Minutes model** (`src/minutes_predictor.py`): two stages. A RandomForest classifier gives P(start), and a RandomForest regressor gives minutes if he starts.
  - Features: lagged minutes, recent starts, a did-not-play flag, totals, cards.
  - Status adjustment: suspended or unavailable → 0; injured or doubtful → × chance of playing.
  - Results: start AUC 0.951. Walk-forward test over GW16–20: minutes MAE 13–14.5, R² 0.58–0.68.
- **Haul model** (`src/points_predictor.py`): a classifier per position (46 features). F1 0.30–0.42. Weak.
- **Combined expected points** (`src/unified_predictor.py`): xP = P(start) × [P(haul)·E(points | haul) + (1−P(haul))·E(points | no haul)].
- XGBoost backtest notebook (FWD MAE 2.46, R² ≈ 0).
- **Cautions:** `sys.path` hacks, 2025-26 hard-coded, training and prediction features built by separate functions (drift risk). `scikit-learn` and `xgboost` are not in current requirements. The trained `.pkl` models (4 × 23 MB) were not migrated; retrain instead.

### `fpl_analysis`
Two data fixes, relevant only if you ever join seasons by name:
- **Ivan Juric** is missing from the 2024-25 `player_idlist`.
- **"Yarmolyuk" should be "Yarmoliuk"** in 2023-24.

Its notebook overwrites the 2023-24 `merged_gw.csv` in place, so don't run it against `data/history/`.

### `fpl_2026_27`
- **Absorbed:**
  - constraints and objective (byte-identical in `fpl_hq/optimiser/`);
  - `transfer_optimizer.py` (since extended with `min_gain`/`hit_cost` and a pooled transfer balance);
  - `main_script.py` (now `pipelines/run_optimiser_week.py`);
  - the four research notebooks (byte-identical in `notebooks/research/`);
  - all data.
- **Do not run `main/test_data_generator.py`.** It overwrites `player_data_26_27.csv` with synthetic data.
- The GW1 `_adj` variants and `backtest_results/{api,gus}` (now ORPHAN in `data/2026-27/`; 27 of 38 api files show a total of 0.00) came from here. Nothing in the code produces them any more (KI-39).

## 15.3 Porting priorities

1. **FPL_Monitor minutes model** → `fpl_hq/ml/`. Add `scikit-learn`, keep the walk-forward test, and replace or augment the rule in `stats/feasible_players.py`.
2. **EWMA expected-points baseline** from `notebooks/research/expected_points.ipynb` → `fpl_hq/projections/`, re-validated walk-forward.
3. **Combined expected points** (minutes × points) as an experiment. Haul metrics are weak.
4. **Validate** on `data/history/2025-26_snapshots/fpl_optimiser_v1` and `fpl_monitor` (point-in-time), never on V2's `gameweek_data.csv`.
5. Optimiser: **captain in the objective** (from V1).

## 15.4 `fpl_hq` git history

| Commit | Date | Change |
|---|---|---|
| `60e2c12` | 2026-09-11 | Initial commit |
| `2ddb182` | 2026-10-12 | Data files removed from git, structure adjusted |
| `caef0cd` | 2026-10-15 | Text and transcript processors improved |
| `7f1e0a5` | 2026-10-15 | `fpl_2026_27` optimiser dependencies added to requirements |
| `2e20848` | 2026-10-15 | Restructured into the `fpl_hq` package with one data layout |
| `e61087f` | 2026-10-15 | Project `CLAUDE.md`, tidied requirements |
| `9cb915d` | 2026-10-15 | Better transcript extraction, `gpt-6-luna`, mid-season transfer optimiser |
| `28d1eea` | 2026-11-30 | Feasible players and fixture-run dashboard |
| `b30795e` | 2026-12-18 | Fixture-run combined view and form lookback, plus the fixture-run and hot-players backtests |

The commit after `b30795e` adds this manual (`docs/`) and loads chapter 1 from `CLAUDE.md`.

Branches: one, `main`, locally and on GitHub. On 2026-12-18 `master` was renamed `main` and the dashboard branch `feasible-players-fixture-run` was folded into it. The old `restructure` branch (`2e20848`, already part of `main`) was deleted.

## 15.5 Archive rules

- Read-only. Never import from it ([Ch. 1 §1.3](01_start_here.md)).
- It holds personal data: the owner's team ID (FPL_Monitor, V1, V3) and squad files (`fpl_optimiser/my_team_override.txt`, `fpl_optimiser_V3/data/my_team_data/`). Don't publish it.
- When porting, copy the code into `fpl_hq/`, adapt it to `paths.py`, add a test, and record the port here.
