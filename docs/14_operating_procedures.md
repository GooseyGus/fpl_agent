# 14 · Operating Procedures

> **Read this when:** running a gameweek, taking over, rolling over to a new season, archiving a season, or fixing an error.
> **Last verified:** 2026-12-18 · `b30795e`.

## 14.1 First week as the new owner

1. Complete the handover checklist ([Ch. 3 §3.6](03_setup_and_environment.md)): code, `data/`, `.env`, your team ID in **both** places.
2. Read the status board ([Ch. 1 §1.4](01_start_here.md)). Know what is broken before trusting any output.
3. Run the free path (§14.2A) and check that your squad shows ★ on the dashboard.
4. Decide whether to restart the paid consensus chain (§14.2B). It needs KI-03 fixed first, and an OpenAI budget.
5. Pick the first improvements from [Ch. 16 §16.5](16_known_issues_and_roadmap.md).

## 14.2 Weekly runbook

N is the **upcoming** gameweek (`is_next`). Work after the previous gameweek finishes and before N's deadline (90 minutes before the first kickoff; the exact time is `deadline_time` in `bootstrap-static`).

### A. Free path (a few minutes): the only path with outputs for GW8–15

```zsh
streamlit run apps/fpl_dashboard.py                  # fixture run + feasible players, live
python -m fpl_hq.gather.my_team                      # squad, bank, free transfers, selling prices
```

1. **Fixture run:** pick your window. Rank by "Opponents + own team", but in double or blank weeks also look at the opponents-only columns (KI-24). Check robustness: is the team #1 in most samples?
2. **Feasible players:** shortlist nailed-on starters (★ shows your own).
3. Apply the backtested rule of thumb: **shortlist on form, pick on fixture** ([Ch. 11 §11.4](11_backtesting.md)).

### B. Full consensus path (paid; last run GW7)

> [!WARNING]
> Step 1 fails for N ≥ 9 until KI-03 is fixed. Every LLM step costs money the first time; re-runs on unchanged inputs are free (cached).

| # | Step | Command / action | Output | Check |
|---|---|---|---|---|
| 1 | Statistics snapshot | `statistics_processor.ipynb`: set `gameweek = N`, Run All | `gwN/data/gw_N_aggregated_player_form.json` and `gw_N_api_data_fixtures.json`, plus files in earlier gameweeks' folders ([Ch. 8 §8.4](08_statistics.md)) | `git diff data/reference` (KI-04) |
| 2 | Transcripts | Put YouTube URLs in `data/<season>/gameweeks/gwN/transcripts/transcript_urls.txt`, then `python -m fpl_hq.gather.fetch_transcript --gameweek N --method text_file` | `gwN/transcripts/<id>.txt` | It sleeps 30–90 s between videos, so expect to wait |
| 3 | Articles | `python -m fpl_hq.gather.fill_text_folder --query fpl --gameweek N --limit 5` **or** URLs in `gwN/text/text_urls.txt` + `python -m fpl_hq.gather.fetch_text --gameweek N --method text_file --min-year <year>` | `gwN/text/*.txt` and the manifest | Skim the files: was the article text extracted? |
| 4 | Transcript LLM | `transcripts_processor.ipynb`: set `gameweek = N`, Run All (**paid**) | name corrections, selection, `gw_N_transcript_extractions.json` | Review the counts printed per pass |
| 5 | Text LLM | `text_processor.ipynb`: set `gameweek = N`, Run All (**paid**) | `gw_N_text_extractions.json` | none |
| 6 | (optional) Names | `streamlit run apps/review_name_resolution.py -- --gameweek N` | Alias edits | Commit `name_aliases.json` |
| 7 | (optional) Comparisons | `python -m fpl_hq.consensus.transcripts.5_comparisons --gameweek N` (**paid**) | `gw_N_transcript_comparisons.json` | Only used by the backtest |
| 8 | Report | `python -m fpl_hq.reports.fpl_report --gameweek N` | `reports/gw_N/gw_N_consensus.csv` and `gw_N_report.md` | **Read stderr for dropped names** (KI-18) |
| 9 | Transfers | `python -m fpl_hq.optimiser.run_transfer_optimiser --gameweek N` (add `--free-transfers K --bank B` if you have already transferred this week) | `optimiser/transfer_plan_gwN.txt` | The score is consensus, not points (KI-37) |
| 10 | Decide | Combine the plan, the report and the dashboard. Choose a captain yourself (not modelled). Make the transfers on the FPL site. | none | none |
| 11 | After the gameweek | `python -m fpl_hq.backtest.run_backtest` | Console tables | Record results in [Ch. 11](11_backtesting.md) when the sample grows |

**Housekeeping each week:**
- commit alias changes;
- keep `data/` backed up;
- delete empty iCloud `"… 2"` duplicate folders;
- update this manual if anything changed.

## 14.3 Running a single stage again

| Goal | Do | Cost |
|---|---|---|
| Rebuild the report after alias edits | Re-run step 8 | Free |
| Re-run extraction after a prompt change | Bump the version, then re-run the notebook | Paid for the affected stage only |
| Re-run everything for an old gameweek after an alias edit | Re-run the notebook | Name resolution is re-paid (alias fingerprint), and so is transcript extraction wherever the corrections change |
| Refresh the dashboard data | "Refresh FPL data" button | Free |

## 14.4 Season rollover (before GW1)

1. **Archive the old season first** (§14.5). It can't be done after the API switches seasons.
2. In `fpl_hq/paths.py`, set `SEASON = "<yyyy-yy>"`. New outputs then go to `data/<new season>/`.
3. **Fix the strings that ignore `SEASON`** (KI-07):
   - `gather/api_interact.py`, `gather/fixture_interact.py`: the `"2026-27"` season and `_26_27` file names;
   - `gather/overall_player_data_25_26.py`: the file name and output name;
   - `optimiser/prepare_data.py`: default `season="2025-26"`;
   - `optimiser/run_optimiser.py`, `run_dual_optimiser.py`: `--season` default and the `player_data_26_27.csv` loaders;
   - help texts that say `data/2026-27/…` (gather modules).
4. **Check FPL rule changes** (free-transfer cap, chips, scoring, squad rules). Update `gather/my_team.py` (`MAX_FREE_TRANSFERS`, chip handling) and `optimiser/constraints/`.
5. **Recompute the GW1 bench thresholds** in `optimiser/constraints/gw1_bench_quality.py` from the season just finished.
6. **Model check:** confirm `MODEL` in `consensus/llm.py` is still offered. A change makes every gameweek you re-run re-pay ([Ch. 7](07_consensus_nlp_pipeline.md)).
7. **Reference data:** keep `name_aliases.json` (players carry over). `element_lookup.json` and `team_lookup.json` are rebuilt by the statistics notebook. Review `text_sources.json`.
8. **Pre-season:**
   - `python -m fpl_hq.gather.api_interact` and `fixture_interact` (round 0);
   - `python -m fpl_hq.optimiser.run_optimiser --gameweek 1` for an initial squad (it uses FPL's `ep_next`).
9. **Expect a thin fixture run early.** It rates teams only on this season's matches, so it is noisy until about GW6, where the backtest starts (KI-26).
10. Update the timeline in [Ch. 2 §2.6](02_system_overview.md), the status board, and the **Last verified** lines.

## 14.5 End-of-season archive (May to July)

1. **Archive the FPL API season** while it is still served:
   - Today: copy `notebooks/research/get_data.ipynb`, set the season strings and point outputs at `data/history/fpl_api/<season>/` and `data/history/history_past.csv`.
   - Watch for its infinite retry loop (KI-10).
   - Better: extract it into `fpl_hq/gather/` first (KI-10).
2. **Add the vaastav season** once published: copy the season folder into `data/history/vaastav/<season>/`, keeping vaastav's file names.
3. **Back up** `data/<season>/` (paid caches, reports, outputs).
4. **Re-run the historical backtests** with the new season and update [Ch. 11](11_backtesting.md) and the dashboard caption.
5. Update [Ch. 5 §5.3](05_data_layout.md).

## 14.6 Troubleshooting

| Symptom | Likely cause | Remedy |
|---|---|---|
| `ModuleNotFoundError: fpl_hq` | Not at the repo root, or the iCloud-hidden `.pth` | `cd` to the root. `chflags nohidden .venv/lib/python3.12/site-packages/__editable__*.pth` ([Ch. 3 §3.3](03_setup_and_environment.md)). |
| `ModuleNotFoundError: pandas` | System Python, not the venv | `source .venv/bin/activate`, or use `.venv/bin/python` |
| Statistics notebook: `FileNotFoundError … gw_{k}_api_data_fixtures.json` | KI-03: cell 5 reads earlier gameweeks' saved files | Fix cell 5 to use `stats.fpl_data` results ([Ch. 8 §8.4](08_statistics.md)) |
| Transcripts notebook: "Missing … aggregated_player_form.json" | Statistics notebook not run for that gameweek | Run step 1 first |
| OpenAI `AuthenticationError` | `OPENAI_API_KEY` is invalid. A missing key fails earlier, with "OPENAI_API_KEY is not set" (transcripts notebook, comparisons) or the OpenAI SDK's missing-key error (text stages). | Fix `.env` (never print the key) |
| OpenAI "model not found" | `MODEL` retired | Update `consensus/llm.py` (re-pays when re-run) |
| A prompt edit changes nothing | Version not bumped, so the cache was reused | Bump `*_PROMPT_VERSION` (KI-11) |
| `fetch_transcript` exits with `IpBlocked` or `RequestBlocked` | YouTube is rate-limiting you | Wait or change network. Re-running resumes (existing files are skipped). |
| An article file is empty or junk | The site blocks scraping, or trafilatura failed | Use another source |
| The report prints `"<name>" was dropped (…): no matching FPL player`, or the backtest prints "dropped N unresolved recommendation(s)" | Unknown name, or a team-level mention ("Emery's Villa players") | Add an alias (review app or by hand), then re-run the report (free) |
| `run_consensus_optimiser`: missing columns | Old GW4 schema expected (KI-31) | Use `run_transfer_optimiser` |
| `run_optimiser` prints a fallback to round 0 | The season table has only round 0 (KI-01) | Treat the output as pre-season projections |
| The optimiser says infeasible | Budget too low (check bank and selling prices), or too many players forced out | Check `python -m fpl_hq.gather.my_team`, then pass `--bank` / `--free-transfers` |
| No ★ on the dashboard | Wrong team ID, or the API error was swallowed | `python -m fpl_hq.gather.my_team --team-id <id>` to see the error |
| The dashboard looks stale | 15-minute cache | Press "Refresh FPL data" |
| `StopIteration` in `my_team` or the fixture run | After GW38 there is no `is_next` | Expected off-season |
| Streamlit ignores `--gameweek` | Missing `--` | `streamlit run app.py -- --gameweek N` |
| A command hangs | A `requests` call with no timeout (KI-06) | Ctrl-C and retry |
| `pytest tests` fails after a move | Broken import | Fix the imports. Numbered modules load via `importlib`. |
| Folders named `"gw_3 2"` | iCloud sync duplicates | Delete them if empty |
