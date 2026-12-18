# 13 · Notebooks

> **Read this when:** running the weekly pipeline notebooks, using or extracting research code, or adding a notebook.
> **Last verified:** 2026-12-18 · `b30795e`.

## 13.1 Overview

| Notebook | Kind | Purpose | Status |
|---|---|---|---|
| `notebooks/pipeline/statistics_processor.ipynb` | Weekly | Pre-deadline player snapshot and fixtures | BROKEN for gameweek ≥ 9 (KI-03) |
| `notebooks/pipeline/transcripts_processor.ipynb` | Weekly, **paid** | Transcript LLM stages 1–4 | WORKING |
| `notebooks/pipeline/text_processor.ipynb` | Weekly, **paid** | Text LLM stages 1–3 | WORKING |
| `notebooks/research/get_data.ipynb` | Research and utility | End-of-season FPL API archive | LEGACY (paths, season hard-coded) |
| `notebooks/research/expected_points.ipynb` | Research | Expected-points heuristics | LEGACY (paths) |
| `notebooks/research/neural_network.ipynb` | Research | PyTorch points model | LEGACY (paths, deps missing) |
| `notebooks/research/Transfer_Squad_Selection.ipynb` | Research | 2020-21 season simulation with PuLP | LEGACY (deps missing) |

Use the `.venv` kernel. Notebook outputs are saved in git, so expect large diffs after a run.

## 13.2 Pipeline notebooks

All three share these traits:
- The first code cell finds the repo root (the folder with `pyproject.toml`), `chdir`s there, adds it to `sys.path`, and imports `fpl_hq.paths`.
- **`gameweek = 7` is hard-coded.** Edit it before each run.
- Later cells depend on variables from earlier ones, so run top to bottom (*Run All*).
- Some markdown cells still describe the old `gw/gw3/…` layout. Trust the code, not the prose (KI-48).

### `statistics_processor.ipynb`

The cell-by-cell description is in [Ch. 8 §8.4](08_statistics.md). It is the first step of every gameweek, and it needs network access to the FPL API (about 700 requests per completed gameweek in cell 8, so it is slow).

> [!WARNING]
> - It overwrites the tracked `data/reference/team_lookup.json` and `element_lookup.json`. Check `git diff data/reference` afterwards (KI-04).
> - It crashes for gameweek ≥ 9 until cell 5 is fixed or the missing GW8+ fixture files are backfilled (KI-03).

### `transcripts_processor.ipynb`

| Step | Does | Writes |
|---|---|---|
| Setup | Loads the roster from `gw_N_aggregated_player_form.json` and `element_lookup.json` (it raises if they are missing and tells you to run the statistics notebook). Sets up the cache folders. | none |
| Pass 1 | Segmentation: 2 workers, 90 s timeout, 5 retries | `segmentation_cache/` |
| Pass 2 | **Name resolution** on all FPL-section text | `gw_N_name_corrections.json` |
| Pass 3 | Selection filter (drops the previous-gameweek review) | `gw_N_transcript_selection.json` |
| Pass 4 | Extraction | `gw_N_transcript_extractions.json` |

> [!NOTE]
> Name resolution, the most token-heavy pass, runs **before** the filter. It pays for text that pass 3 then throws away. Swapping passes 2 and 3 would cut cost (KI-13).
>
> The notebook does not run stage 5. Run `python -m fpl_hq.consensus.transcripts.5_comparisons --gameweek N` separately.

### `text_processor.ipynb`
- Loads the numbered stage files by **relative** path with `importlib.util.spec_from_file_location("text_filter", Path("fpl_hq/consensus/text/1_filter_text.py"))`. This works because the setup cell `chdir`s to the root.
- Runs filter (`segment_words=10`), then selection, then extraction.
- Writes `gw_N_text_extractions.json`.

## 13.3 Research notebooks

None of them import `fpl_hq` or have the root-setup cell. They use **relative paths from the old layout** (`../data/…`, `data/vaastav_data`), so they won't find files unmodified. If you run them from `notebooks/research/`, they can create `notebooks/data/…`, which `.gitignore` does not cover (KI-47). They were saved with other Python versions (3.14.3, 3.12.5) and reference the 2025-26 season.

### `get_data.ipynb`: end-of-season archiver

- **Does:** archives one season from the FPL API:
  - bootstrap, fixtures, teams, element types;
  - `element-summary` for every player, giving `merged_gw`, `history_past` and season totals;
  - a check that per-gameweek points add up to the season totals (2025-26: 841 players, 380 fixtures, 29,747 rows).
- **Produced:** `data/history/fpl_api/2025-26/`, `2024-25/` and `history_past.csv`.
- **Issues:**
  - The season `"2025-26"` (and the prior `"2024/25"`) is hard-coded, so running it now would save 2026-27 data under 2025-26 names.
  - `get_element_summary` retries in an unbounded `while True`, with no timeout, and catches every error (a 404 loops forever).
- **Plan:** extract it into `fpl_hq/gather/` as an archiver driven by `paths.SEASON`. It is needed every May ([Ch. 14 §14.5](14_operating_procedures.md)).

### `expected_points.ipynb`: expected-points heuristics (2025-26)

| Model | MAE | R² |
|---|---|---|
| Last gameweek's points | 1.142 | −0.190 |
| Rolling 5-gameweek mean | 1.044 | 0.193 |
| + home/away ×1.05/0.95 | 1.042 | 0.196 |
| EWMA-5 | 1.022 | 0.214 |
| EWMA-5 + home/away | 1.021 | 0.217 |
| + opponent adjustment by position (α 0.156 FWD/MID, −0.365 DEF/GK)¹ | 1.012 (v2: 1.016), against 1.013 without | 0.230 (v2: 0.227), against 0.229 |

EWMA is an exponentially weighted moving average.

¹ Scored from GW2 on, a different evaluation set from the rows above, so compare it only with its own 1.013 baseline. A single α = 0.089 for attackers moved MAE only from 2.080 to 2.077 (FWD/MID with more than 1 minute).

- **Caveats:**
  - Every tuning choice was made on the test season (no holdout).
  - League averages use the full season (look-ahead).
  - The tables use different row sets, so the MAEs are not strictly comparable.
  - Double gameweeks are handled three different ways.
  - Re-running creates duplicate `_x`/`_y` columns. Cell 35 is buggy but unused.
- **Plan:** extract cell 18 (rolling predictor), cell 8 (GW1 prior and positional fallback), the home/away multiplier, the opponent adjustment (cells 38 and 40) and the metric helper into `fpl_hq/projections/`. Re-validate walk-forward.

### `neural_network.ipynb`: PyTorch MLP

- **Model:** 47 → 128 → 64 → 32 → 1, on lags 1–3 of 13 stats plus position, `was_home` and value. Trained on 2021-25 and tested on 2025-26.
- **Result:** test MAE 0.991, vs 1.159 for last gameweek and 1.079 for a rolling 3-gameweek mean.
- **Issues:**
  - Lags are grouped by `element` only, and element ids are reassigned each season, so lags can mix different players.
  - Small double-gameweek leak.
  - Mixed position labels (GK / GKP / AM).
  - No seeds or validation split.
  - `torch` and `scikit-learn` are not installed (KI-44).

### `Transfer_Squad_Selection.ipynb`: 2020-21 season simulation

- **Does:** a full-season loop with the PuLP 12-variable transfer model (the origin of `optimiser/transfer_optimizer.py`), plus heuristics for captaincy, auto-substitution and chips, using vaastav `xP`. Result: 4,634 points after hits (264 paid transfers cost 1,056 points; 5,690 before penalties).
- **Issues:**
  - Downloads vaastav files from GitHub at run time.
  - Needs `tabulate` (not installed).
  - Applies a 5-free-transfer cap to 2020-21, when the cap was 2.
  - Bench hits are not deducted.
  - Chips are refunds, not simulations.
  - `NameError` if a chip never fires; uses `eval()`.
- **Value:** the season-simulation harness has no counterpart in `fpl_hq`. It would belong in `fpl_hq/backtest/` (see [Ch. 16 §16.4](16_known_issues_and_roadmap.md)).

## 13.4 Rules for notebooks

1. Reusable logic belongs in `fpl_hq/`. A notebook should only orchestrate and display.
2. Start every new notebook with the root-setup cell from the pipeline notebooks, and use `fpl_hq.paths` for every path.
3. Never put API keys in cells. Load `.env` with `load_dotenv(PROJECT_ROOT / ".env")`.
4. Paid LLM calls run only through the `consensus/` stage functions, with their caches.
5. When a notebook's behaviour changes, update this chapter and [Ch. 14](14_operating_procedures.md).
