# 4 · Repository Map and Entry Points

> **Read this when:** looking for where something lives, what a file does, or how to run it.
> **Last verified:** 2026-12-18 · `b30795e`. About 11.8k lines of Python.

## 4.1 Top level

```
fpl_hq/                        repo root (GitHub repo "fpl_agent")
├── CLAUDE.md                  AI agent instructions; loads docs/01_start_here.md
├── README.md                  short intro, partly outdated (KI-48)
├── pyproject.toml             package metadata; dependencies read from requirements.txt
├── requirements.txt           dependency version ranges (Ch. 3 §3.5)
├── .gitignore                 ignores .env, .venv, data/* except data/reference/, archive/, .vscode/
├── .env                       secrets, not in git (Ch. 3 §3.4)
├── docs/                      this manual
├── fpl_hq/                    the Python package (§4.2)
│   ├── paths.py               every file location; SEASON
│   ├── gather/                fetching: FPL API, YouTube, websites, Reddit          → Ch. 6
│   ├── stats/                 FPL data loader, feasible players, fixture run        → Ch. 6, 8
│   ├── consensus/             LLM pipelines (transcripts/, text/), Bradley–Terry    → Ch. 7
│   ├── reports/               deterministic consensus report (+ legacy v2)          → Ch. 9
│   ├── optimiser/             PuLP squad and transfer models                        → Ch. 10
│   ├── backtest/              signal and model backtests                            → Ch. 11
│   ├── projections/           EMPTY placeholder for expected-points models
│   └── ml/                    EMPTY placeholder for machine-learning models
├── apps/                      Streamlit dashboard and name-resolution review        → Ch. 12
├── pipelines/                 run_optimiser_week.py                                 → Ch. 10
├── notebooks/
│   ├── pipeline/              weekly notebooks: statistics, transcripts, text       → Ch. 13
│   └── research/              exploration notebooks (old paths)                     → Ch. 13
├── tests/test_imports.py      import smoke test                                     → Ch. 3 §3.7
├── notes/to_do.txt            old to-do list; stale, ignore
├── data/                      all data; not in git except data/reference/           → Ch. 5
└── archive/                   legacy projects; not in git, read-only                → Ch. 15
```

## 4.2 Package contents

Status words are defined in [Ch. 1 §1.6](01_start_here.md).

### `fpl_hq/paths.py` (41 lines)
- **Constants:** `PROJECT_ROOT`, `SEASON`, `DATA_DIR`, `REFERENCE_DIR`, `HISTORY_DIR`, `SEASON_DIR`, `GAMEWEEKS_DIR`, `SEASON_DATA_DIR`, `REPORTS_DIR`, `OPTIMISER_OUTPUT_DIR`, `BACKTEST_OUTPUT_DIR`, `ENV_FILE`.
- **Functions:** `gw_dir(N)` → `gameweeks/gwN`, `gw_data_dir(N)` → `gameweeks/gwN/data`, `gw_report_dir(N)` → `reports/gw_N`, `vaastav_season_dir(season)`.
- There is no constant for `data/history/fpl_api/`.

### `fpl_hq/gather/`, [Ch. 6](06_fpl_api_and_data_gathering.md)
| File | Lines | Purpose | Status |
|---|---|---|---|
| `api_interact.py` | 173 | Appends a `bootstrap-static` snapshot as "round N" to `season_data/player_data_26_27.csv` | STALE (KI-01, KI-02) |
| `fixture_interact.py` | 157 | The same for fixtures → `fixture_data_26_27.csv` | STALE |
| `my_team.py` | 99 | Live squad: picks, free transfers, bank, selling prices → `SquadState` | WORKING |
| `overall_player_data_25_26.py` | 54 | Saves *current* bootstrap players under a 2025-26 file name | LEGACY (KI-07) |
| `fetch_transcript.py` | 287 | YouTube captions → `gwN/transcripts/<video_id>.txt` | WORKING |
| `discover_text.py` | 713 | Finds candidate articles (RSS, sitemaps, page links, Reddit) and prints JSON | WORKING |
| `fill_text_folder.py` | 157 | Finds articles inside the gameweek's publish window and saves them as `batch_NN.txt` | WORKING |
| `fetch_text.py` | 525 | Downloads one URL, Reddit thread or RSS item, or a URL list, into `gwN/text/` | WORKING |

### `fpl_hq/stats/`, [Ch. 6 §6.3](06_fpl_api_and_data_gathering.md) and [Ch. 8](08_statistics.md)
| File | Lines | Purpose | Status |
|---|---|---|---|
| `fpl_data.py` | 86 | Dashboard data loader: bootstrap, fixtures, minutes and xG per player per match. Caches finalised gameweeks. | WORKING |
| `feasible_players.py` | 126 | Minutes-reliability filter | WORKING |
| `fixture_run.py` | 301 | Team-strength and opponent-ease model, plus the robustness check | WORKING |

### `fpl_hq/consensus/`, [Ch. 7](07_consensus_nlp_pipeline.md)
| File | Lines | Purpose | Status |
|---|---|---|---|
| `llm.py` | 9 | `MODEL = "gpt-6-luna"`, `DETERMINISTIC` request settings | WORKING |
| `bradley_terry.py` | 162 | Bradley–Terry–Davidson fit from comparisons plus stance anchors | WORKING (used only by backtest) |
| `transcripts/1_segmentation.py` | 221 | Splits a transcript into FPL / non-FPL sections | WORKING |
| `transcripts/2_name_resolution.py` | 616 | Maps spoken names to FPL players | WORKING |
| `transcripts/3_selection_filter.py` | 321 | Drops sections reviewing the previous gameweek | WORKING |
| `transcripts/4_extraction.py` | 277 | 1–5 player stances with supporting quotes | WORKING |
| `transcripts/5_comparisons.py` | 365 | Head-to-head player comparisons (CLI) | WORKING |
| `text/1_filter_text.py` | 476 | FPL / non-FPL filter for articles | WORKING |
| `text/2_selection_filter.py` | 312 | Drops retrospective sections (older policy) | WORKING (KI-16) |
| `text/3_extract_text.py` | 278 | Player stances from articles | WORKING (KI-19) |

### `fpl_hq/reports/`, [Ch. 9](09_reports.md)
| File | Lines | Purpose | Status |
|---|---|---|---|
| `fpl_report.py` | 8 | CLI wrapper that calls `deterministic_report.main` | WORKING |
| `deterministic_report.py` | 545 | Consensus CSV and markdown report | WORKING |
| `fpl_report_v2.py` | 1158 | Old heuristic and LLM report. Still supplies `load_name_resolution_helpers`. | LEGACY (KI-29) |
| `get_current_squad_concensus.py` | 162 | Joins the previous gameweek's saved picks with the consensus CSV | WORKING (KI-32) |

### `fpl_hq/optimiser/`, [Ch. 10](10_optimisers.md)
| File | Lines | Purpose | Status |
|---|---|---|---|
| `constraints/*.py` | 13–96 each | Budget, squad size, max 3 per club, positions and formation, force-bench, GW1 bench quality | WORKING |
| `objective_function.py` | 14 | Maximise starters' `ep_next` (or `xP`) | WORKING |
| `prepare_data.py` | 112 | Loads vaastav gameweek files (default season 2025-26) | LEGACY |
| `squad_state.py` | 86 | `SquadState` class, saved and loaded as JSON | WORKING |
| `transfer_optimizer.py` | 360 | 12-variable transfer model (MILP) | WORKING |
| `run_optimiser.py` | 449 | Full squad selection from the season table | STALE DATA (KI-01, KI-34) |
| `run_dual_optimiser.py` | 837 | Compares four squads built from four expected-points variants | STALE DATA (KI-35) |
| `run_consensus_optimiser.py` | 184 | Squad that maximises consensus | BROKEN (KI-31) |
| `run_transfer_optimiser.py` | 122 | Transfers for the live squad that maximise consensus | WORKING (KI-37) |

### `fpl_hq/backtest/`, [Ch. 11](11_backtesting.md)
| File | Lines | Purpose | Status |
|---|---|---|---|
| `data.py` | 96 | Loads snapshots, final points and consensus | WORKING |
| `signals.py` | 74 | Signal builders (consensus, BT, ownership, transfers, form, form×fixture) | WORKING |
| `run_backtest.py` | 147 | This-season backtest of consensus, BT and baselines | WORKING |
| `fixture_run_backtest.py` | 189 | Multi-season test of the fixture run | WORKING |
| `hot_players_backtest.py` | 194 | Form vs fixture among in-form players | WORKING |

### `apps/`, `pipelines/` and `tests/`
| File | Lines | Purpose | Status |
|---|---|---|---|
| `apps/fpl_dashboard.py` | 19 | Streamlit navigation: fixture run (default page) and feasible players | WORKING |
| `apps/dashboard_data.py` | 62 | Cached loaders shared by the pages | WORKING |
| `apps/fixture_run.py` | 242 | Fixture-run page | WORKING |
| `apps/feasible_players.py` | 103 | Feasible-players page | WORKING |
| `apps/review_name_resolution.py` | 554 | Reviews name resolution. **Writes `name_aliases.json`.** | WORKING |
| `pipelines/run_optimiser_week.py` | 75 | Refreshes the season tables, then runs `run_dual_optimiser` | BROKEN (KI-36) |
| `tests/test_imports.py` | 15 | Imports every module | WORKING |

## 4.3 Entry points

Run every command from the repo root. Commands marked **paid** call OpenAI. Cached results are free.

| Command | Does | Status | Ch. |
|---|---|---|---|
| `streamlit run apps/fpl_dashboard.py` | Dashboard: fixture run and feasible players | WORKING | 12 |
| `streamlit run apps/review_name_resolution.py -- --gameweek N` | Review name resolution (default N=4). Can write aliases. | WORKING | 12 |
| `python -m fpl_hq.stats.feasible_players [--window 5] [--min-minutes 75] [--short-allowed 1] [--short-floor 60]` | Prints feasible players | WORKING | 8 |
| `python -m fpl_hq.stats.fixture_run [--start N] [--window 5] [--decay 1.0] [--metric xg\|goals]` | Prints the fixture-run ranking (opponents-only view) | WORKING | 8 |
| `python -m fpl_hq.gather.api_interact [N]` | Adds a player snapshot as round 0 or N to the season table | STALE | 6 |
| `python -m fpl_hq.gather.fixture_interact [N]` | Same for the fixture table | STALE | 6 |
| `python -m fpl_hq.gather.my_team [--team-id ID]` | Prints the live squad, free transfers, bank and selling prices | WORKING | 6 |
| `python -m fpl_hq.gather.overall_player_data_25_26` | Saves current bootstrap players to a misnamed CSV | LEGACY | 6 |
| `python -m fpl_hq.gather.fetch_transcript --gameweek N --method text_file [--languages en]` | Captions for every URL in `transcript_urls.txt` | WORKING | 6 |
| `python -m fpl_hq.gather.fetch_transcript <url_or_id> [--gameweek N \| --out F] [--name S]` | One video (stdout if no destination) | WORKING | 6 |
| `python -m fpl_hq.gather.discover_text {rss\|hybrid\|reddit} --query Q [--limit 10]` | Prints candidate articles as JSON. `rss` and `hybrid` also take `--gameweek N [--strict-gameweek]`; `rss` takes `--feed URL`; `reddit` takes `--subreddit` and `--sort` and needs the Reddit credentials. | WORKING | 6 |
| `python -m fpl_hq.gather.fill_text_folder --query fpl --gameweek N [--limit 5] [--feed URL] [--strict-gameweek] [--name-prefix batch]` | Finds and saves articles in the gameweek's publish window | WORKING | 6 |
| `python -m fpl_hq.gather.fetch_text --gameweek N --method text_file [--min-year YEAR]` | Saves every URL in `text_urls.txt` | WORKING | 6 |
| `python -m fpl_hq.gather.fetch_text {url\|reddit\|rss-item} <value> [--gameweek N] [--match T] [--index 0]` | Saves one source | WORKING | 6 |
| `notebooks/pipeline/statistics_processor.ipynb` | Gameweek statistics snapshot | BROKEN for N ≥ 9 (KI-03) | 13 |
| `notebooks/pipeline/transcripts_processor.ipynb` | Transcript LLM stages 1–4, **paid** | WORKING | 7, 13 |
| `notebooks/pipeline/text_processor.ipynb` | Text LLM stages 1–3, **paid** | WORKING | 7, 13 |
| `python -m fpl_hq.consensus.transcripts.5_comparisons --gameweek N [--model M]` | Head-to-head comparisons, **paid** | WORKING | 7 |
| `python -m fpl_hq.consensus.text.1_filter_text --gameweek N [--segment-words 180] [--max-workers 4] [--refresh]` | Warms the text filter cache only; writes no output file. **Paid.** | PARTIAL (KI-19) | 7 |
| `python -m fpl_hq.reports.fpl_report --gameweek N [--output CSV]` | Consensus CSV and markdown report | WORKING | 9 |
| `python -m fpl_hq.reports.get_current_squad_concensus --gameweek N [--squad-path] [--consensus-path]` | Prints the squad with consensus scores | WORKING | 9 |
| `python -m fpl_hq.reports.fpl_report_v2 --gameweek N [--no-llm] [--model M]` | Legacy report (paid unless `--no-llm`) | LEGACY | 9 |
| `python -m fpl_hq.optimiser.run_transfer_optimiser --gameweek N [--team-id] [--free-transfers] [--bank] [--min-gain 0.5] [--hit-cost 1.0]` | Transfer plan for the live squad | WORKING | 10 |
| `python -m fpl_hq.optimiser.run_optimiser --gameweek N [--budget-cap 100] [--prev-squad F] [--no-open-report]` | Squad selection from `ep_next` | STALE DATA | 10 |
| `python -m fpl_hq.optimiser.run_dual_optimiser --gameweek N [--prev-squad F] [--bench-…]` | Four-variant squad comparison | STALE DATA | 10 |
| `python -m fpl_hq.optimiser.run_consensus_optimiser [--input CSV] [--output CSV] [--budget-cap]` | Consensus squad | BROKEN | 10 |
| `python pipelines/run_optimiser_week.py [N]` | Refreshes data, then runs the dual optimiser | BROKEN | 10 |
| `python -m fpl_hq.backtest.run_backtest [--gameweeks 4 5 7] [--output CSV]` | Consensus and baseline backtest | WORKING | 11 |
| `python -m fpl_hq.backtest.fixture_run_backtest [--window 5] [--first-start 6] [--lookbacks L …]` | Fixture-run backtest, 2018-19 onwards. With `--lookbacks` (e.g. `5 13 season`) it runs only the lookback sweep. | WORKING | 11 |
| `python -m fpl_hq.backtest.hot_players_backtest [--top 10 20 30 60 all] [--opponent-only]` | Form vs fixture backtest | WORKING | 11 |
| `pytest tests` | Import smoke test (56 cases) | WORKING | 3 |

## 4.4 Code conventions

- **Numbered stage files** (`1_segmentation.py` and so on) are not valid Python identifiers, so they can't be imported with `import`. Use `importlib.import_module("fpl_hq.consensus.transcripts.2_name_resolution")`. The text notebook loads them by file path with `importlib.util.spec_from_file_location`.
- **CLIs:**
  - Most modules have `main()` with `argparse`, run with `python -m`.
  - `api_interact` and `fixture_interact` read a bare `sys.argv[1]`.
  - `text/3_extract_text.py` has no `main()` even though its docstring shows a command.
- **Style:**
  - 4-space indentation, except tabs in `gather/fetch_text.py`, `consensus/text/1_filter_text.py`, `consensus/text/2_selection_filter.py` and `reports/get_current_squad_concensus.py`.
  - Folder names use British spelling (`optimiser`). Some files use American spelling (`transfer_optimizer.py`) (KI-45).
- **Layering:** see [Ch. 2 §2.4](02_system_overview.md). Cross-package imports to know about:
  - `gather/my_team.py` → `optimiser.squad_state`
  - `optimiser/run_transfer_optimiser.py` → `reports.deterministic_report` (`NEUTRAL_STANCE`)
  - `reports/deterministic_report.py` and `backtest/data.py` → `reports.fpl_report_v2.load_name_resolution_helpers` → `consensus/transcripts/2_name_resolution.py`
  - `backtest/data.py` → private `deterministic_report._source_scores` and `_combined_ranked`
  - `apps/dashboard_data.py` → `gather.my_team`, `stats.*`
  - `backtest/*` → `stats.fixture_run`, `consensus.bradley_terry`
- **Git:** one branch, `main`, pushed to GitHub. Commit straight to it (single maintainer).
- **Docstrings:** 33 of the 51 modules in `fpl_hq/`, `apps/` and `pipelines/` have one describing purpose and CLI. The 18 without include transcript stages 1–4, the optimiser constraints and `run_optimiser`. Several still mention `data/2026-27/…` literally, or pre-restructure paths (KI-07, KI-48).
