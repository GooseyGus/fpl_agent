# 9 · Reports

> **Read this when:** changing the consensus maths, report sections or CSV columns, or touching `fpl_hq/reports/`.
> **Last verified:** 2026-12-18 · `b30795e`.

## 9.1 Overview

| Module | Role | Status |
|---|---|---|
| `reports/fpl_report.py` | CLI entry point: `python -m fpl_hq.reports.fpl_report --gameweek N [--output CSV]` | WORKING |
| `reports/deterministic_report.py` | Builds the consensus CSV and markdown report. No LLM, no network. | WORKING |
| `reports/fpl_report_v2.py` | Old report (heuristic score, optional LLM summary, HTML). Still imported for one helper. | LEGACY (KI-29) |
| `reports/get_current_squad_concensus.py` | Prints your saved squad with each player's consensus | WORKING (KI-32) |

## 9.2 Inputs and outputs

**Inputs** (in `data/<season>/gameweeks/gwN/data/`):

| File | Required? |
|---|---|
| `gw_N_transcript_extractions.json` | No. Missing means empty. |
| `gw_N_text_extractions.json` | No. Missing means empty. |
| `gw_N_aggregated_player_form.json` | **Yes** (roster, ownership, form, fixtures) |
| `data/reference/element_lookup.json` | Its existence is checked. `invert_element_lookup()` exists but is unused. |

**Outputs** (in `data/<season>/reports/gw_N/`):
- `gw_N_consensus.csv`: the current schema ([Ch. 5 §5.6](05_data_layout.md)). It is the optimiser's input.
- `gw_N_report.md`: the human-readable report. `--output` overrides the CSV path.

## 9.3 Matching names to players

`assign_player_ids()` resolves each recommendation's `player_name` to an element id with `resolve_supported_player_id`: alias → exact → unique last name → fuzzy last name (0.75) → fuzzy full name (0.78) → alias hits in the quote ([Ch. 7 §7.5](07_consensus_nlp_pipeline.md)). The helper is loaded via `fpl_report_v2.load_name_resolution_helpers`.

> [!CAUTION]
> **Unresolved names are dropped with a line on stderr. The report does not stop.** The README says the join is exact and that the report "stops and lists unmatched names". That is wrong (KI-18, KI-48).
>
> Text names go through fuzzy matching here, because the text pipeline has no name-resolution stage. A fuzzy match can pick the wrong player. Check stderr after every run.

## 9.4 Consensus maths

1. **Per-source stance:** for each player and source (one video or one article), the mean of that source's stances. Repeat mentions in a source add no extra votes.
2. **Consensus score:** a shrunk mean over sources, `(Σ source stances + NEUTRAL_STANCE × PRIOR_WEIGHT) / (n_sources + PRIOR_WEIGHT)`, with `NEUTRAL_STANCE = 3.0` and `PRIOR_WEIGHT = 2`. A single source at 5 scores 3.67. Five sources at 5 score 4.43.
3. **Calculated three times:** transcripts only, text only, and combined. The combined score pools both tracks' per-source stances and treats every video and article as one source. With 40 videos and 9 articles (GW7), transcripts dominate.
4. **Spread:** `stance_deviation` = population standard deviation of the per-source stances.

> [!CAUTION]
> The combined score mixes two stance scales that are defined differently ([Ch. 7 §7.7](07_consensus_nlp_pipeline.md), KI-15).

## 9.5 Report sections (`build_report`)

| Section | Rule |
|---|---|
| Transcript consensus / Website text consensus / Combined consensus | Ranked by consensus score, then source count, then mention count |
| Strong consensus | Combined score ≥ 3.75 **and** ≥ 2 sources |
| Avoid | Combined score ≤ 2.75 (no minimum source count: one "don't buy" scores 2.67 and is listed) |
| Divided | ≥ 2 mentions **and** stance deviation ≥ 0.9 |
| Under the radar | Mean stance ≥ 4, ≤ 2 sources, ownership < 10% |
| Full index | Every player mentioned |
| Player evidence | Supporting quotes per player |

**Signal labels** (`signal_labels`):
- *broad positive consensus*: ≥ 3 sources and mean ≥ 4;
- *multiple negative sources*: ≥ 2 sources and mean ≤ 2.5;
- *analysts disagree*: ≥ 2 mentions and deviation ≥ 0.9;
- *enthusiasm ahead of recent xGI*: MID or FWD, mean ≥ 4, xGI per 90 < 0.25;
- *positive view with limited recent minutes*: mean ≥ 4, recent minutes < 180;
- *availability X%*: chance of playing not 100 or null.

Fixture text uses FPL's FDR from the aggregated snapshot ([Ch. 8 §8.5](08_statistics.md)).

**Code-health notes:**
- `build_report` and `build_consensus_csv` compute everything twice.
- `_combined_ranked` contains dead variables (`combined_map`, `combined`).
- The report header says players are matched "by exact player name and ID", which isn't accurate.
- `backtest/data.py` imports the private `_source_scores` and `_combined_ranked` (KI-30).

## 9.6 Legacy report: `fpl_report_v2.py`

- Combines a heuristic `data_score` with a sentiment score, 50/50. The `data_score` is: points per appearance ×4 (capped at 25), xGI per 90 ×20 (capped at 20), minutes per appearance ÷ 4 (capped at 20), (6 − FDR)×4, (6 − run FDR)×3, opponent goals against, and chance of playing ÷ 10.
- Can call OpenAI for a summary (`--model`; `--no-llm` turns it off). **This breaks the rule that LLM calls live only in `consensus/`.**
- Writes HTML only (`gw_3_report.html` and `gw_5_report.html` exist). Its `markdown_table` helper is never called.
- `latest_public_squad` looks in the pre-restructure path `gw/gw*/`, so it always returns nothing.
- Still imported by `deterministic_report` and `backtest/data.py` for `load_name_resolution_helpers`. Move that helper (for example into `consensus/`) before deleting the file (KI-29).

## 9.7 Squad and consensus view

`python -m fpl_hq.reports.get_current_squad_concensus --gameweek N [--squad-path F] [--consensus-path F]`
- Joins `gw_{N-1}_my_team_picks.json` (saved by the statistics notebook) with `reports/gw_N/gw_N_consensus.csv`, and prints a CSV sorted by combined consensus.
- The file name is misspelt ("concensus"), and the file uses tabs.
- It overlaps with `gather/my_team.py`, which reads the live squad. Saved picks exist only for GW1–6, so it fails from `--gameweek 8` (KI-32).
