# 2 · System Overview

> **Read this when:** you need the big picture before changing anything, or need to know how the parts connect.
> **Last verified:** 2026-12-18 · `b30795e`.

## 2.1 Purpose

FPL managers pick 15 players within a £100m budget and make transfers each gameweek before a deadline. `fpl_hq` supports one manager (the repo owner) with:

- **evidence:** what experts recommend, who plays full minutes, who has easy fixtures;
- **decisions:** a legal squad or transfer plan from an optimiser;
- **validation:** backtests showing whether a signal predicts points.

It is a single-user research tool, not a service. There is no server, database, scheduler or CI. Everything runs on demand from the repo root.

## 2.2 Architecture

```
EXTERNAL SOURCES
  FPL API · YouTube captions · websites / RSS / Reddit · vaastav GitHub archive (past seasons)
        │
        ▼
GATHER (Ch. 6) ──────────────────────────────────────────────────────────────────────────
  gather/api_interact, fixture_interact ──▶ season_data/*.csv          (round 0 only, KI-01)
  gather/my_team ─────────────────────────▶ live squad, in memory      (used by optimiser, dashboard)
  stats/fpl_data ─────────────────────────▶ gwN/data/gw_N_live.json    (cache for the dashboard)
  statistics_processor.ipynb ─────────────▶ gwN/data/gw_N_aggregated_player_form.json + 3 more
  gather/fetch_transcript ────────────────▶ gwN/transcripts/<video_id>.txt
  gather/discover_text → fill_text_folder
                       → fetch_text ──────▶ gwN/text/<slug>.txt
  manual: get_data.ipynb, vaastav copy  ──▶ data/history/
        │
        ▼
ANALYSE ─────────────────────────────────────────────────────────────────────────────────
  STATS (Ch. 8)                        CONSENSUS, LLM (Ch. 7)
  feasible_players ◀── fpl_data        transcripts: 1 segment → 2 names → 3 filter → 4 extract
  fixture_run      ◀── fpl_data                     └─▶ 5 comparisons → bradley_terry
                                       text:        1 filter → 2 select → 3 extract
        │                                    │  gw_N_transcript_extractions.json
        │                                    │  gw_N_text_extractions.json
        ▼                                    ▼
DECIDE ──────────────────────────────────────────────────────────────────────────────────
  DASHBOARD (Ch. 12)                   REPORTS (Ch. 9) ──▶ reports/gw_N/gw_N_consensus.csv + .md
  apps/fpl_dashboard.py                      │
                                             ▼
                                       OPTIMISERS (Ch. 10)
                                       run_transfer_optimiser ◀── consensus CSV + live squad
                                       run_optimiser, run_dual_optimiser ◀── season_data ep_next

VALIDATE (Ch. 11) ───────────────────────────────────────────────────────────────────────
  run_backtest:          consensus, Bradley–Terry, baselines vs final points (GW4, 5 and 7 this season)
  fixture_run_backtest,
  hot_players_backtest:  fixture and form signals vs past seasons (data/history/vaastav/)
```

> [!NOTE]
> There are really **two disconnected products**:
> - **A. Weekly consensus chain:** transcripts and articles → LLM → report → transfer optimiser. Run by hand through notebooks. Paused since GW7.
> - **B. Live statistics dashboard:** FPL API → feasible players and fixture run. Free, fast, used weekly.
>
> They share no outputs. The dashboard doesn't show consensus, and the optimisers don't use the statistics. Joining them is the main roadmap item ([Ch. 16 §16.5](16_known_issues_and_roadmap.md)).

## 2.3 One gameweek, end to end (chain A)

| Step | Action | Writes (under `data/<season>/`) |
|---|---|---|
| 1 | `statistics_processor.ipynb`: fetch fixtures, player stats and the owner's picks, then aggregate | `gameweeks/gwN/data/gw_N_aggregated_player_form.json` and 3 more files |
| 2 | `fetch_transcript`: download YouTube captions | `gameweeks/gwN/transcripts/<video_id>.txt` |
| 3 | `fetch_text` / `fill_text_folder`: download articles | `gameweeks/gwN/text/<slug>.txt` and the source manifest |
| 4 | `transcripts_processor.ipynb`: LLM stages 1–4 | `gw_N_name_corrections.json`, `gw_N_transcript_selection.json`, `gw_N_transcript_extractions.json` |
| 5 | `text_processor.ipynb`: LLM stages 1–3 | `gw_N_text_extractions.json` |
| 6 | (optional) `5_comparisons`: head-to-head player comparisons | `gw_N_transcript_comparisons.json` |
| 7 | `fpl_report`: deterministic consensus | `reports/gw_N/gw_N_consensus.csv`, `gw_N_report.md` |
| 8 | `run_transfer_optimiser`: best transfers for the live squad | `optimiser/transfer_plan_gwN.txt` |

The exact commands are in [Ch. 14 §14.2](14_operating_procedures.md).

## 2.4 Packages and layers

| Layer | Package | Depends on |
|---|---|---|
| Foundation | `fpl_hq/paths.py` | none |
| Gather | `fpl_hq/gather/` | paths; **`optimiser.squad_state`** (from `my_team`, an inversion) |
| Analyse | `fpl_hq/stats/`, `fpl_hq/consensus/` | paths, gather |
| Decide | `fpl_hq/reports/` | consensus (`2_name_resolution`), **legacy `fpl_report_v2`** |
| Decide | `fpl_hq/optimiser/` | gather, **reports** (`NEUTRAL_STANCE`, consensus CSV) |
| Validate | `fpl_hq/backtest/` | stats, consensus, **private functions of reports** |
| Present | `apps/`, `pipelines/`, `notebooks/` | everything above |
| Placeholder | `fpl_hq/projections/`, `fpl_hq/ml/` | nothing (empty) |

The bold dependencies break the clean one-way flow the README describes (KI-38).

## 2.5 Design principles

1. **One path module.** `fpl_hq/paths.py` defines every location. Changing `SEASON` moves all season outputs to `data/<new season>/`. Several modules still hard-code the season (KI-07).
2. **A gameweek folder is the unit of work.** All inputs, caches and outputs for gameweek N live in `data/<season>/gameweeks/gwN/`.
3. **LLM upstream, determinism downstream.** LLM results are saved as JSON. Everything after (reports, optimisers, backtests) is plain, repeatable Python.
4. **Pay once.** Every LLM call is cached on disk, keyed by a hash of the stage name, prompt version, model and inputs ([Ch. 7 §7.3](07_consensus_nlp_pipeline.md)).
5. **Point-in-time snapshots.** `gw_N_aggregated_player_form.json` is captured before the deadline, so backtests use only what was known then. In practice this is only partly achieved (KI-02, KI-03).
6. **A human checks the names.** Player-name mapping can be reviewed in a Streamlit app, and decisions are stored in a hand-curated alias file.
7. **Three ways to run things:**
   - CLIs (`python -m fpl_hq.<pkg>.<module>`) for single steps;
   - notebooks for the weekly LLM pipeline;
   - Streamlit for interactive analysis.

## 2.6 Season timeline (2026-27)

| Date | Event |
|---|---|
| Jun–Oct 2026 | The predecessor project `fpl_2026_27` (now in `archive/legacy/`) builds the pre-season optimiser and research notebooks |
| 6–15 Aug 2026 | Pre-season snapshot saved as "round 0" in the season tables. GW1 squads optimised (`optimiser/optimal_team_gw1*.txt`). |
| 2026-09-11 | First `fpl_hq` commit |
| GW1–2 | Statistics files only |
| GW3–7 (Sep–Oct) | NLP pipeline run for GW3, 4, 5 and 7, complete only for GW5 and GW7 ([Ch. 5 §5.5](05_data_layout.md)). Reports exist for those four. GW6 has no NLP data. |
| 2026-10-15 | Restructured into the `fpl_hq` package. Model moved to `gpt-6-luna`. Transfer optimiser added (`transfer_plan_gw7.txt`). **Last NLP run.** |
| 2026-11-30 | Dashboard committed: feasible players and fixture run |
| Dec 2026 | Fixture-run combined view and lookback added, plus two historical backtests (committed 2026-12-18 as `b30795e`) |
| 2026-12-18 | GW15 finalised. This manual written. `master` renamed to `main`, and all work pushed to GitHub. |

[Ch. 15](15_history_and_archive.md) covers the earlier projects (2025-26 season).
