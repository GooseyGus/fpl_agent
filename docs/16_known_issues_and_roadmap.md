# 16 · Known Issues, Gaps and Roadmap

> **Read this when:** before relying on any output, before planning work, and whenever you find or fix a problem.
> **Last verified:** 2026-12-18 · `b30795e`. Compiled from a full read of the repository.

## 16.1 How to use this chapter

- Each issue has a permanent ID (`KI-nn`), referenced across the manual. **Never renumber.** New issues take the next free number.
- **Severity:**
  - **P1**: can lead to wrong FPL decisions, lost data or money, or blocks a handover;
  - **P2**: silently inaccurate output, a broken feature, or real cost waste;
  - **P3**: maintainability or cosmetic.
- When fixed, move the row to §16.7 *Resolved*, with the date and commit, and update the status board ([Ch. 1 §1.4](01_start_here.md)).

## 16.2 The big picture: structural and logical weaknesses

1. **Two disconnected products.**
   - The weekly LLM consensus chain feeds the transfer optimiser.
   - The live statistics (fixture run, feasible players) feed only the dashboard.
   - No component combines expert opinion, fixtures and minutes into one decision ([Ch. 2 §2.2](02_system_overview.md)).
2. **No reliable point-in-time data in season.**
   - The season tables stopped at pre-season (KI-01).
   - "Round N" snapshots are mislabelled (KI-02).
   - The statistics notebook builds form from score-less files (KI-03).
   - So the squad optimisers use stale projections, and this season's decisions can't be audited or backtested properly.
3. **The decision engine optimises the wrong thing.**
   - The transfer optimiser maximises the sum of expert stances, not points (KI-37).
   - There is no points projection (KI-42).
   - Captaincy, multi-week planning and chips are absent (KI-33).
4. **The analyses contradict each other.**
   - Transcript and text stances use different scales but are averaged together (KI-15).
   - The default fixture-run view ignores double and blank gameweeks (KI-24).
   - There are five separate fixture-difficulty methods (KI-28).
5. **Validation is inverted.**
   - The fixture run is well validated over 8 seasons, but no decision uses it.
   - The consensus, which drives the optimiser, has 3 gameweeks of evidence (KI-40).
6. **Fragile operations.**
   - Hard-coded gameweek, season and team ID (KI-07, KI-08).
   - Notebooks that depend on cell state, and no one-command weekly run.
   - No backups of `data/` (KI-46).
7. **Cost control is well designed but has sharp edges.** The caches are solid, but prompt edits without a version bump (KI-11), alias edits (KI-12), pass order (KI-13) and batching (KI-20) waste money or hide changes.
8. **Legacy code still carries weight.**
   - The "legacy" report supplies a core helper and contains an LLM call (KI-29).
   - Duplication is widespread (KI-06, KI-22, KI-35).
   - The tests only check imports (KI-43).

## 16.3 Issue register

### Data and gathering
| ID | Sev | Issue | Where | Suggested fix |
|---|---|---|---|---|
| KI-01 | P1 | The season tables hold only pre-season round 0. `run_optimiser` and `run_dual_optimiser` silently fall back to round 0 `ep_next` for every in-season gameweek. | `gather/api_interact.py`, `fixture_interact.py`; loaders in `optimiser/run_optimiser.py`, `run_dual_optimiser.py` | A pre-deadline snapshot job that saves bootstrap and fixtures into `gwN/data/` each week. Make the optimisers fail loudly when the gameweek's snapshot is missing. |
| KI-02 | P1 | "Round N" is a bootstrap snapshot taken at fetch time (cumulative totals; `ep_next` is for the next gameweek). `force_gw` relabels today's data. The optimisers read round N's `ep_next` as gameweek N's (off by one). | `api_interact.init_or_update_player_data`, `pipelines/run_optimiser_week.py` | Key snapshots by "captured before the GW N deadline", with a timestamp. Drop `force_gw`. |
| KI-03 | P1 | Statistics notebook cell 5 builds team goal form from earlier gameweeks' saved fixture files, which are saved before kick-off (GW4: 0 of 10 scores, GW7: 0 of 10). `opponent_form` is therefore silently incomplete. It raises `FileNotFoundError` if any of the last 5 files is missing, so **it fails for gameweek ≥ 9**. | `notebooks/pipeline/statistics_processor.ipynb` cell 5 | Compute form from live results (`stats.fixture_run.team_matches` on `fpl_data.load_all()`) |
| KI-04 | P2 | The statistics notebook overwrites the tracked `team_lookup.json` and `element_lookup.json` on every run | Cell 7 | Write to the season folder. Regenerate reference files only at season start. |
| KI-05 | P3 | `element-summary` is fetched for every player once per completed gameweek (about 700 × gameweeks requests) | Cell 8 | One pass per run (each summary already has the whole season), or `event/N/live` |
| KI-06 | P3 | About ten modules define their own FPL API constants and helpers. Five have no timeout and none retry. Reddit session, user agent and gameweek regex are duplicated. | `gather/*`, `optimiser/*`, `pipelines/*` | One `fpl_hq/gather/fpl_api.py` client (timeout, retry, cache) |
| KI-07 | P3 | The season is hard-coded outside `paths.SEASON`: `_26_27` file names, `"2026-27"`, `overall_player_data_25_26.py`, the `prepare_data` default 2025-26, `--season` defaults, help texts | Listed in [Ch. 14 §14.4](14_operating_procedures.md) | Derive everything from `paths.SEASON` |
| KI-08 | P2 | The owner's team ID is hard-coded twice | `gather/my_team.DEFAULT_TEAM_ID`, statistics notebook `my_team_id` | Read `FPL_TEAM_ID` from `.env` or a config file |
| KI-09 | P3 | `fetch_text --method text_file` downloads before checking for an existing file. `fill_text_folder` re-runs overwrite `batch_NN` with different articles. Crude `ucl` substring block. Placeholder user agent. | `gather/fetch_text.py`, `fill_text_folder.py`, `discover_text.py` | Check existence first, name files by slug, tighten the block list |
| KI-10 | P1 | No end-of-season archiver or vaastav downloader in the package. `get_data.ipynb` is hard-coded to 2025-26 and retries forever. A season's API data is gone once the next season starts. | `notebooks/research/get_data.ipynb` | `fpl_hq/gather/archive_season.py` plus a vaastav fetch script. A calendar reminder each May. |

### Consensus (NLP)
| ID | Sev | Issue | Where | Suggested fix |
|---|---|---|---|---|
| KI-11 | P2 | Cache keys exclude the prompt text. Editing a prompt without bumping `*_PROMPT_VERSION` silently reuses old answers. | Every stage `_cache_key` | Hash the prompt template into the key |
| KI-12 | P2 | Any edit to `name_aliases.json` invalidates name-resolution caches for every past gameweek, and transcript-extraction caches wherever the re-run corrections differ | `2_name_resolution.py` (`aliases_fingerprint`) | Key only on the aliases relevant to the chunk, or apply aliases after the LLM call |
| KI-13 | P2 | The transcript notebook runs name resolution (the most expensive pass) **before** the selection filter, so it pays for text that is later dropped | `transcripts_processor.ipynb` | Swap passes 2 and 3, after checking the filter doesn't need corrected names |
| KI-14 | P3 | Name resolution sends the full alias map and roster with every 20k-character chunk | `2_name_resolution.py` | Send only each mention's candidates |
| KI-15 | P1 | The transcript and text stance scales are worded differently, and text allows several records per source. The report averages both into `combined_consensus`, which the transfer optimiser uses. | `4_extraction.py`, `3_extract_text.py`, `deterministic_report._combined_ranked` | One shared stance definition and one record per player per source (bump versions) |
| KI-16 | P2 | The text pipeline has drifted from the transcript one: no name resolution (fuzzy matching in the report instead), an older v1 selection policy, duplicated filter logic, tab indentation | `consensus/text/*` | Converge on one pipeline with shared code |
| KI-17 | P2 | Transcripts longer than 80,000 characters are silently truncated | `1_segmentation.TRANSCRIPT_CHAR_LIMIT` | Chunk long transcripts, or at least log the truncation |
| KI-18 | P2 | Extraction silently drops unresolved players. The report drops unresolved names with only a stderr line. Team-level mentions ("Emery's Villa players") come out as player names. | `4_extraction.py`, `deterministic_report.assign_player_ids` | Save the unresolved list, show the count in the report, tighten the extraction prompt |
| KI-19 | P3 | `3_extract_text.py` advertises a CLI but has no `main()`. The `1_filter_text` CLI only warms the cache, using `segment_words=180` where the notebook uses 10 (different keys). | `consensus/text/` | CLIs that write outputs, one default |
| KI-20 | P3 | Text extraction caches batches of 4 sources, so one added article invalidates every later batch | `3_extract_text.py` | Cache per source |
| KI-21 | P3 | Caches accumulate stale entries (GW7: 110 name-resolution files for 40 transcripts), and the review app shows them | `*_cache/`, `apps/review_name_resolution.py` | Keep a manifest of current keys. The app reads only those. Optional prune tool that asks for confirmation. |
| KI-22 | P3 | Cache helpers are copied into 8 stage files. Numbered module names need `importlib`. Notebooks rely on cell globals. | `consensus/*` | `consensus/cache.py`, plus a runner module per pipeline |
| KI-23 | P2 | Pipeline paused since GW7. Comparisons and Bradley–Terry are produced but only the backtest uses them. | none | Decide whether to revive or retire. If reviving, fix KI-03/13/15 first and add `pipelines/run_consensus_week.py`. |
| KI-49 | P2 | Single LLM dependency (`gpt-6-luna`), with no evaluation set to check a model swap and no cost or token logging. A model change invalidates every cache. | `consensus/llm.py` | A small gold set (one gameweek of hand-checked extractions). Log tokens and cost per stage. |

### Statistics
| ID | Sev | Issue | Where | Suggested fix |
|---|---|---|---|---|
| KI-24 | P2 | The fixture-run **combined** view, the dashboard default, averages per fixture, so double and blank gameweeks don't count. `att`/`def` do count them. | `stats/fixture_run.fixture_run` | Add per-gameweek totals for the combined columns, or show both |
| KI-25 | P3 | The fixture-run CLI lacks `--combined`, `--lookback`, `--home-strength` and `--venue-weight`. The dashboard caption hard-codes backtest numbers and cites analyses that aren't in the repo. The lookback help claims a "3–15 GW lookbacks" backtest, but only 5, 13 and season were saved. The home-advantage help says "0 = ignore venue", but the opponent's home/away record still counts through the venue weight. | `stats/fixture_run.main`, `apps/fixture_run.py` | Add the flags, build the caption from the saved CSV, re-run the full sweep |
| KI-26 | P3 | Own ratings aren't adjusted for opponents faced. Early-season ratings (GW1–5) rest on very few matches; the backtests start at GW6. | `stats/fixture_run.Model` | A prior from last season that shrinks towards current form, and opponent-adjusted ratings |
| KI-27 | P3 | The `stats/__init__` docstring promises an xG over/under-performance analysis that doesn't exist | `fpl_hq/stats/__init__.py` | Implement it or remove the claim |
| KI-28 | P2 | Five fixture-difficulty methods ([Ch. 8 §8.5](08_statistics.md)). The report, optimisers and backtest use FPL FDR. The best-validated method (fixture run) is unused by any decision, and FDR was never a backtest baseline. | Several | Standardise on `stats.fixture_run`, and add FDR as a baseline |

### Reports and optimisers
| ID | Sev | Issue | Where | Suggested fix |
|---|---|---|---|---|
| KI-29 | P2 | The legacy `fpl_report_v2.py` is still imported for `load_name_resolution_helpers`. It contains an OpenAI call path, which breaks the LLM rule. `latest_public_squad` is broken. | `reports/deterministic_report.py`, `backtest/data.py` | Move the helper into `consensus/`, then delete v2 |
| KI-30 | P3 | `deterministic_report` computes everything twice, has dead code, claims an "exact" join in its header, and its private functions are imported by the backtest | `reports/deterministic_report.py` | Compute once and expose a public scoring API |
| KI-31 | P2 | There are two consensus CSV schemas. `run_consensus_optimiser` needs the old `Consensus` column, and its default input is hard-coded to GW4, so it is broken. | `optimiser/run_consensus_optimiser.py` | Port it to `combined_consensus`, or retire it |
| KI-32 | P3 | `get_current_squad_concensus.py`: misspelt name, tab-indented, uses saved picks (none after GW7), overlaps `my_team` | `reports/` | Use `my_team.fetch_my_squad` and rename the file |
| KI-33 | P1 | No optimiser models captaincy (2× points), bench value, a multi-week horizon, free-transfer banking or chips | `optimiser/*` ([Ch. 10 §10.6](10_optimisers.md)) | See §16.4 |
| KI-34 | P2 | `run_optimiser`: `--ep-column` and `--use-enriched` unused; the saved squad always has bank 0 and FT 1; captain = first row; the fallback marks all 15 as starters; stale help text | `optimiser/run_optimiser.py` | Fix, or retire in favour of the transfer optimiser on projections |
| KI-35 | P3 | `run_dual_optimiser` actually runs four variants with copy-pasted loaders. `gus_ep_next = total_points/38` changes scale during the season. The `adv_opp` fixture multiplier spans 0.8–1.0, not the 0.8–1.2 its comment claims (a neutral run scores 0.9). Dead code, no timeouts. | `optimiser/run_dual_optimiser.py` | One runner that takes a score column. Fix the multiplier to `1.2 - 0.1 × (weighted - 1)`. |
| KI-36 | P2 | `run_optimiser_week.py` defaults to the `is_current` gameweek (should be `is_next`), forces mislabelled snapshots, and needs a chain of saved squads that doesn't exist | `pipelines/run_optimiser_week.py` | Rebuild on the live `my_team` squad and `is_next` |
| KI-37 | P1 | The transfer optimiser maximises the sum of consensus stances. Unmentioned players get 3.0. Fixtures, minutes and price are ignored. `min_gain` and `hit_cost` are in stance units (a −4 hit = 1.0 by default). | `optimiser/run_transfer_optimiser.py` | Score = projected points, with consensus as one input (§16.4) |
| KI-38 | P3 | Layering inversions: gather → optimiser (`SquadState`), optimiser → reports, reports → legacy v2, backtest → private report functions. The README's "one-way flow" isn't true. | Several | Move `SquadState` to a shared models module, and `NEUTRAL_STANCE` into `consensus/` |
| KI-39 | P3 | Orphan outputs with no producer: the GW1 `_adj` variants (`season_data/`, `optimiser/`), `backtest/api/gw*_api.txt`, `backtest/gus/` (38 `gwN_gus.txt` files). `data/reference/team_lookup.json` is written but never read. | `data/2026-27/`, `data/reference/` | Move to `data/history/legacy/`, or delete once confirmed unused |

### Validation, engineering and operations
| ID | Sev | Issue | Where | Suggested fix |
|---|---|---|---|---|
| KI-40 | P2 | The consensus backtest covers 3 gameweeks, too few for any conclusion | `backtest/run_backtest.py` | Grow the sample, or backtest on the 2025-26 snapshots |
| KI-41 | P3 | The historical backtests write into the season-scoped folder. The fixture-run backtest uses fixtures as played (slight look-ahead). Both need vaastav data. | `backtest/fixture_run_backtest.py`, `hot_players_backtest.py` | Use `data/history/backtests/`, and document the look-ahead |
| KI-42 | P1 | No points-projection or minutes model in the package (`projections/` and `ml/` are empty). Decisions rely on FPL `ep_next`, naive heuristics, or stances. | `fpl_hq/projections/`, `fpl_hq/ml/` | §16.4 and §16.5 |
| KI-43 | P2 | The tests only check imports. Nothing tests the FPL rules (free transfers, selling price), constraints, fixture-run maths, consensus maths or name resolution. There is no `testpaths` setting, so plain `pytest` also runs a legacy `archive/` test that calls the live FPL API. | `tests/`, `pyproject.toml` | Unit tests on small fixtures, plus CI with GitHub Actions. Set `testpaths = ["tests"]`. |
| KI-44 | P3 | `altair` is imported but not declared. `youtube-transcript-api>=0.6` is too loose (the code needs 1.x). Research dependencies (`torch`, `scikit-learn`, `tabulate`) aren't declared, while `seaborn` is declared but unused. No lock file. | `requirements.txt` | Declare them, add `requirements-research.txt`, add a lock |
| KI-45 | P3 | Mixed tabs and spaces. British and American spelling (`optimiser/transfer_optimizer.py`). Misspelt or misleading file names. | Several | One formatting sweep (for example ruff) |
| KI-46 | P2 | `data/` (except `reference/`) and `archive/` aren't in git and have no backup. Paid caches and irreplaceable snapshots live on one iCloud-synced machine (iCloud also creates `"… 2"` duplicates and hides `.pth` files). | `data/`, `archive/` | Scheduled, versioned backup. Record where it lives in [Ch. 3](03_setup_and_environment.md). |
| KI-47 | P3 | The research notebooks use pre-restructure relative paths and have no root-setup cell. Run from their folder, they write to `notebooks/data/`, which isn't gitignored. | `notebooks/research/*` | Add the root cell and `paths`. Ignore `**/data/`. |
| KI-48 | P3 | README inaccuracies: "exact join… report stops" (it drops names); "each archived project keeps its own git history" (4 of 7); "delete a cache folder" (conflicts with `CLAUDE.md`); "one-way flow". Notebook markdown shows old paths. `notes/to_do.txt` is stale. | `README.md`, notebooks, `notes/` | Trim the README to an intro that points to `docs/` |

## 16.4 Overlaps and missing pillars

**Overlaps** (several implementations of one concern):

| Concern | Implementations | Keep |
|---|---|---|
| FPL API access | About ten modules (KI-06) | One client |
| Fixture difficulty | Five methods (KI-28) | `stats/fixture_run.py` |
| Points estimate | FPL `ep_next`; `gus_ep_next` (÷38); FDR multipliers (`opp`, `adv_opp`); v2 `data_score`; `signals.form` / `form_fixture`; research EWMA; research NN; archive FPL_Monitor xP | One `projections/` module |
| Current squad | `my_team` (live); statistics notebook picks (saved); `get_current_squad_concensus` (saved); pipeline squad chain (saved JSON) | `gather/my_team.py` |
| Opinion pipelines | Transcripts (5 stages) vs text (3 stages), with duplicated filter logic | One pipeline |
| Reports | `deterministic_report` vs `fpl_report_v2` | `deterministic_report` |
| Squad optimisers | `run_optimiser`, `run_dual_optimiser`, `run_consensus_optimiser`, `run_transfer_optimiser` | One runner with a pluggable score |
| Minutes reliability | `feasible_players` rule vs the archive ML model | Port the ML model; keep the rule as a baseline |
| Cache helpers | 8 copies (KI-22) | `consensus/cache.py` |

**Missing pillars** (capabilities an FPL decision system needs that don't exist):

1. **Points projection per player per gameweek.** Combine P(plays 60+) × expected returns (goals, assists, clean sheet from `stats.fixture_run`) with form, validated walk-forward. Home: `fpl_hq/projections/`.
2. **Minutes and availability model.** Port the FPL_Monitor two-stage model ([Ch. 15 §15.3](15_history_and_archive.md)). Home: `fpl_hq/ml/`.
3. **Decision engine.** A multi-week transfer planner (3–6 gameweeks, free-transfer banking, hits in points), captain and vice-captain, bench order, and a chip planner.
4. **Point-in-time capture.** A pre-deadline snapshot job (bootstrap, fixtures, your squad) every gameweek, so decisions can be audited and backtested.
5. **Decision-quality backtest.** A season simulator scoring whole strategies, building on the idea in `Transfer_Squad_Selection.ipynb`, using the 2025-26 snapshots.
6. **One-command weekly run and a config file** (season, team ID, model, thresholds), replacing notebook edits.
7. **Quality infrastructure.** Unit tests, CI, linting, LLM cost logging, and an evaluation set.
8. **Source discovery for YouTube.** Video URLs are chosen by hand each week.
9. **Integration.** Show consensus on the dashboard, and fixture and minutes data in the report.

## 16.5 Recommended roadmap

| Phase | Goal | Items |
|---|---|---|
| 0. Handover hygiene (about a day) | Nothing is lost and the new owner can run it | KI-46 backup · KI-08 team ID in `.env` · KI-48 trim the README · delete iCloud duplicates |
| 1. Data integrity | Trustworthy, point-in-time inputs | Pre-deadline snapshot job replacing `api_interact`/`fixture_interact` (KI-01, KI-02) · fix notebook cell 5 using `fpl_data` (KI-03) · stop overwriting reference files (KI-04) · shared API client (KI-06) · `SEASON` everywhere (KI-07) · season archiver (KI-10) |
| 2. Consistent analysis | The parts agree | Combined fixture run per gameweek (KI-24) · one stance scale, name resolution for text (KI-15, KI-16) · standardise fixture difficulty (KI-28) · remove `fpl_report_v2` (KI-29) · fix or retire the broken runners (KI-31, KI-34–36) · decide the NLP pipeline's future (KI-23) |
| 3. Projections and decisions | Optimise expected points | Minutes model (port) → points projection → transfer optimiser on projections, with captain and horizon (KI-33, KI-37, KI-42) · consensus as a feature, validated on the snapshots (KI-40) · decision-quality backtest |
| 4. Engineering (in parallel) | Safe to change | Unit tests for the FPL rules and maths, plus CI (KI-43) · lint (KI-45) · shared cache module (KI-22) · cost logging and eval set (KI-49) · dependency hygiene (KI-44) |

## 16.6 Decisions for the owner

These shape the roadmap and are not answerable from the code:
1. **Keep the paid NLP consensus?** It has been paused since GW7, its evidence covers 3 gameweeks, and it has a real cost. Revive it as one input to a projection, or retire it?
2. **What is the primary weekly tool?** The dashboard (manual judgement) or the optimiser (automated plan)? This decides where Phase 3 effort goes.
3. **Is `fpl_report_v2.py` safe to delete** once its helper is moved?
4. **Where should `data/` backups live?**

## 16.7 Resolved

| ID | Fixed on | Commit | Note |
|---|---|---|---|
| KI-50 | 2026-12-18 | `b30795e` | Unpushed work. Everything is now on GitHub `main` (renamed from `master`), the only branch. |
