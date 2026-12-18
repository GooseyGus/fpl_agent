# 1 · Start Here

> **Read this when:** always. `CLAUDE.md` loads this chapter into every AI session. Humans: read it once, then go to the chapter you need.
> **Last verified:** 2026-12-18 against `main` @ `b30795e`.

## 1.1 What this product is

`fpl_hq` is a personal Fantasy Premier League (FPL) analysis workbench. Each gameweek it helps answer three questions: who to transfer in, who to start, and who to avoid. It does this with four kinds of analysis:

| Pillar | What it does | Main code |
|---|---|---|
| Expert consensus (NLP) | An LLM reads YouTube transcripts and FPL articles and turns them into 1–5 player stances. Those are averaged into a consensus and also fitted as a Bradley–Terry ranking. | `fpl_hq/consensus/`, `fpl_hq/reports/` |
| Statistics | Which players reliably play 75+ minutes ("feasible players"), and which teams have the easiest upcoming opponents ("fixture run") | `fpl_hq/stats/`, `apps/` |
| Optimisation | PuLP integer programs (exact solvers that choose from yes/no options) that pick a legal 15-man squad or the best transfers | `fpl_hq/optimiser/` |
| Backtesting | Checks each signal against points that were actually scored | `fpl_hq/backtest/` |

The day-to-day tool is the Streamlit dashboard (`streamlit run apps/fpl_dashboard.py`). When active, the NLP pipeline runs through Jupyter notebooks once per gameweek. It has been paused since GW7.

## 1.2 Contents

| # | Chapter | Covers |
|---|---|---|
| 1 | Start here (this file) | Safety rules, status board, where to look, how to keep this manual current |
| 2 | [System overview](02_system_overview.md) | Architecture, data flow, design principles, season timeline |
| 3 | [Setup and environment](03_setup_and_environment.md) | Install, `.env`, iCloud caveat, dependencies, handover checklist |
| 4 | [Repository map and entry points](04_repository_map.md) | Every file and its purpose, every runnable command, module dependencies |
| 5 | [Data layout](05_data_layout.md) | Every data folder and file: who writes it, who reads it, whether it can be regenerated |
| 6 | [FPL API and data gathering](06_fpl_api_and_data_gathering.md) | API endpoints, `gather/`, `stats/fpl_data.py`, transcripts, articles, Reddit |
| 7 | [Consensus NLP pipeline](07_consensus_nlp_pipeline.md) | LLM stages, prompts, caching and cost, name resolution, stance scales, Bradley–Terry |
| 8 | [Statistics](08_statistics.md) | Feasible players, the fixture-run model, the statistics notebook, fixture-difficulty methods |
| 9 | [Reports](09_reports.md) | Consensus report maths, sections, CSV schemas, legacy report |
| 10 | [Optimisers](10_optimisers.md) | Constraints, objectives, the five runners, the transfer model, squad state |
| 11 | [Backtesting](11_backtesting.md) | The three backtests, their methods, results to date, caveats |
| 12 | [Frontends](12_frontends.md) | Dashboard pages, name-resolution review app, caching, adding pages |
| 13 | [Notebooks](13_notebooks.md) | Weekly pipeline notebooks and research notebooks |
| 14 | [Operating procedures](14_operating_procedures.md) | Weekly runbook, season rollover, end-of-season archive, troubleshooting |
| 15 | [History and archive](15_history_and_archive.md) | How the project evolved, legacy projects, what is worth porting |
| 16 | [Known issues and roadmap](16_known_issues_and_roadmap.md) | Issue register (KI-xx), overlaps, missing pillars, recommended plan |
| 17 | [Glossary](17_glossary.md) | FPL and repository terms |

## 1.3 Safety instructions

> [!WARNING]
> **These rules protect money, hand-curated data and secrets. Follow them on every task.**
>
> 1. **Never delete, clear or "refresh" `*_cache/` folders** in `data/<season>/gameweeks/gwN/`. They hold paid OpenAI results. Re-running a consensus stage on an old gameweek, or passing `--refresh`, costs money. ([Ch. 7 §7.3](07_consensus_nlp_pipeline.md))
> 2. **When you change a prompt, bump that stage's `*_PROMPT_VERSION`.** Cache keys do not include the prompt text. Without a bump, old answers are silently reused. ([Ch. 7 §7.3](07_consensus_nlp_pipeline.md))
> 3. **`data/reference/name_aliases.json` is hand-curated.** Never regenerate or overwrite it. Edit it by hand or through `apps/review_name_resolution.py`. Any edit invalidates the cached name resolution, and usually the cached extraction, of every past gameweek. ([Ch. 7 §7.5](07_consensus_nlp_pipeline.md))
> 4. **Secrets live in `.env`** (`OPENAI_API_KEY`, `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`). Never print, log, `cat` or commit them.
> 5. **`data/` is not in git** (only `data/reference/` is). Anything deleted there cannot be restored from git. `data/history/2025-26_snapshots/` cannot be downloaded again from anywhere.
> 6. **Every file location comes from `fpl_hq/paths.py`.** Never hard-code a path. The season is `SEASON` there.
> 7. **LLM calls belong only in `fpl_hq/consensus/`.** Reports must stay deterministic. (One legacy exception still exists: KI-29.)
> 8. **`archive/` is legacy and read-only.** Never edit it or import from it.
> 9. **Run everything from the repo root.** iCloud can hide the editable-install `.pth` file. ([Ch. 3 §3.3](03_setup_and_environment.md))
> 10. **`notebooks/pipeline/statistics_processor.ipynb` overwrites the tracked `data/reference/team_lookup.json` and `element_lookup.json`.** Run `git diff data/reference` after every run (KI-04).

> [!CAUTION]
> **Be polite to external services.** The FPL API has no published rate limit but will block abusive clients. `fetch_transcript` deliberately sleeps 30–90 s between YouTube videos to avoid IP blocks. Do not remove these delays.

## 1.4 Status board (2026-12-18)

GW15 is the latest finalised gameweek.

| Component | Status | State |
|---|---|---|
| Dashboard (`apps/fpl_dashboard.py`) | WORKING | Live FPL data. Last used 2026-12-18. |
| Feasible players and fixture run (`fpl_hq/stats/`) | WORKING | Live FPL data. The fixture run has opponents-only and combined views and a form-lookback setting. |
| Historical backtests (fixture run, hot players) | WORKING | Need `data/history/vaastav/`, which is not in git. |
| Consensus NLP pipeline | PAUSED | Last run for GW7 (2026-10-15). GW8–15 have no NLP outputs. |
| Consensus report | WORKING | Only for gameweeks that have extractions (GW3–5, GW7) |
| Transfer optimiser | WORKING (weak) | Maximises the sum of consensus stances, not points (KI-37) |
| `run_optimiser`, `run_dual_optimiser` | STALE DATA | The season tables only hold pre-season "round 0", so these use pre-season `ep_next` (KI-01) |
| `run_consensus_optimiser` | BROKEN | Expects the old GW4 CSV schema (KI-31) |
| `pipelines/run_optimiser_week.py` | BROKEN | Picks the wrong gameweek by default, and needs a chain of saved squads that doesn't exist (KI-36) |
| `statistics_processor.ipynb` | WILL FAIL | For any gameweek ≥ 9, because the GW8–15 fixture files are missing (KI-03) |
| `fpl_hq/projections/`, `fpl_hq/ml/` | EMPTY | Placeholders only (KI-42) |
| Research notebooks | LEGACY | Use pre-restructure paths and won't run unmodified (KI-47) |

## 1.5 Where to look

| I want to… | Read |
|---|---|
| Set up a new machine or take over the repo | [3](03_setup_and_environment.md), then [14 §14.1](14_operating_procedures.md) |
| Run this week's analysis | [14 §14.2](14_operating_procedures.md) |
| Find what a file does or how to run it | [4](04_repository_map.md) |
| Find where an output is stored, or what a JSON or CSV contains | [5](05_data_layout.md) |
| Fetch new data, or add a website or YouTube source | [6](06_fpl_api_and_data_gathering.md) |
| Change a prompt, the LLM model or a pipeline stage | [7](07_consensus_nlp_pipeline.md) (read §7.3 first) |
| Change the fixture-run or minutes logic, or the dashboard | [8](08_statistics.md), [12](12_frontends.md) |
| Change the consensus maths or report sections | [9](09_reports.md) |
| Change squad or transfer optimisation | [10](10_optimisers.md) |
| Test whether a signal or model actually works | [11](11_backtesting.md) |
| Build an expected-points or minutes model | [16 §16.4](16_known_issues_and_roadmap.md), [13](13_notebooks.md), [15 §15.3](15_history_and_archive.md) |
| Start a new season | [14 §14.4](14_operating_procedures.md) |
| Fix an error | [14 §14.6](14_operating_procedures.md), then [16](16_known_issues_and_roadmap.md) |
| Look up a term (DGW, `ep_next`, stance, ease…) | [17](17_glossary.md) |

## 1.6 Maintaining this manual

The manual is only useful while it matches the code. **Update it in the same change as the code. That is part of the task, not a follow-up.**

**When:** after any change to behaviour, files, commands, CLI flags, data layout, outputs, dependencies, analysis results or known issues. Pure refactors that change none of these need no update.

**How:**
1. Use the table below to find the chapters affected.
2. Correct the facts where they live. Each fact should live in one chapter; other chapters link to it.
3. Update that chapter's **Last verified** line with today's date and the commit.
4. Issues:
   - Fixed: move it to the *Resolved* table in [Ch. 16](16_known_issues_and_roadmap.md), with the date.
   - New: add it with the next free `KI-` number.
   - Never renumber issues.
5. Update the status board (§1.4) if a component's status changed.
6. New term: add it to [Ch. 17](17_glossary.md). New command: add it to the entry-point table in [Ch. 4](04_repository_map.md). New data file: add it to [Ch. 5](05_data_layout.md).
7. After moving or renaming files, run `pytest tests`.
8. **AI agents:** end every task by saying which chapters you updated, or why none needed updating.

| If you change… | Update chapter(s) |
|---|---|
| `fpl_hq/paths.py`, folder layout, any output file | 5, 4 |
| `requirements.txt`, `pyproject.toml`, `.env` keys, setup steps | 3 |
| `fpl_hq/gather/*`, `fpl_hq/stats/fpl_data.py`, API usage | 6 |
| `fpl_hq/consensus/*`, prompts, `PROMPT_VERSION`s, LLM model | 7 |
| `fpl_hq/stats/*` | 8 |
| `fpl_hq/reports/*` | 9 |
| `fpl_hq/optimiser/*`, `pipelines/*` | 10 |
| `fpl_hq/backtest/*`, or new backtest results | 11 |
| `apps/*` | 12 |
| `notebooks/*` | 13 |
| The weekly process, the season, or how errors are fixed | 14 |
| `archive/` contents, or porting legacy code | 15 |
| A bug, gap or limitation found or fixed | 16 (and §1.4) |
| A new top-level folder or entry point | 4, and §1.2 / §1.5 here |

**Writing rules:**
- Describe what the code does now, in the present tense. Plans and recommendations go in Ch. 16.
- Write paths relative to the repo root, in backticks. `N` means a gameweek number. `<season>` means the value of `SEASON` (currently `2026-27`).
- Status words: WORKING, PARTIAL, STALE (correct code, out-of-date data), BROKEN, LEGACY, ORPHAN (a file with no producer), EMPTY, PAUSED, AT RISK (work or data could be lost).
- Callouts: `[!WARNING]` for anything that costs money or risks data or secrets. `[!CAUTION]` for things that silently give wrong results. `[!NOTE]` and `[!TIP]` for context and shortcuts.
- Keep it concise. Use tables over prose, and name functions rather than line numbers, because line numbers go stale.
